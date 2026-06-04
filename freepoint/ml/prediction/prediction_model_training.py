import sys
from os.path import isdir, realpath, dirname, basename, join
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

## Util
import traceback
import sys
import argparse
import datetime
from rich.progress import Progress
from datetime import datetime
import matplotlib.pyplot as plt
# from torchsummary import summary

## Data
from os import getpid, mkdir, listdir
from pathlib import Path
from collections import OrderedDict
import numpy as np
from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import load_input_features, load_output_features, pad_tailing, save_logs, fill_nan, drop_nan, negative_log_likelihood_loss, halving_random_parameter_search, train_model, TCNBlockLayer, unpack_batch, ModelKeys, SpatialGCN, STGCN, STGCNTCNFusionHead, extract_pose_tensor, UPPER_BODY_SKELETON_EDGES, UPPER_BODY_SKELETON_JOINTS

## Torch ML
### Model
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

### Training
import torch.optim as optim
import scipy.stats as stats
    
# Output Options:
#   Regression:
#     1. 1D vector representing Yaw and Pitch of predicted ray.
#     2. 2D vector representing the mean and standard deviation for a distribution over the yaw and pitch of the ray. 
#       - Similar to above, but should be able to better learn where poses are ambiguous by providing
#     3. 1D vector representing Yaw and Pitch but via Bayes-by-backpropogation, which will allow us to extract a confidence value
#       - Change weights and samples to distributions, instead of point values
#       - Model nodes can better encompass data variability/ambiguity and we can extract a confidence value for the prediction.
#
#   Classification: Do not do
#     1. 2D Matrix where rows and columns represent yaw and pitch, respectively.
#       - Value in cell represents confidence in that value being the pointing pose
#       - Hopefully this will be better for cases where pose alone could be 2 different vectors (e.g. where 2 participants may adopt a similar pose while pointing in sufficiently different directions).
#       - Matrix size defines resolution, how much do we need? Do we want more resolution for a specific region?
#       - Our data only covers pointing within small a given FoV, cells for outside this will be useless...
#       - Could possibly do this with pointing detection, e.g. if a value above 0.7 is seen, then also assume pointing being performed?

# Input Length:
#   - Do we train with the start phase, or just the hold-phase?
#   - Do we define length based on average (+s.d.) number of frames until minimum error to target? Then pad frames not yet received?
#   - Do we encode the gesture in an ongoing manner and train model on just that?

# Input features:
#   - Should only care about the pointing hand and upper body, no need to include non-pointing hand or legs.
#   - Should we include whether the hand is dominant or not?
#   - Only use pointing datasets
#   - Only use right-handed data - since all data has been mirrored we can assume for pointing prediction we provide data to the pointing hand, so we don't need features from other hand.

# Models:
#   Transformer:
#       Fixed length input, using attention heads, encoders and decoders (convert any )
#   LSTM: RNN, timeseries, variable length input, slower to train due to batching issues, can be bayesian
#   TCN:  CNN, fixed window, lowest complexity, can be bayesian

### Models
## Can change to bayesian using:
# 1:  Bayesian-torch (bayesian by backpropogation), just call function from lib to convert model to use distributions for weights and outputs
# 2:  Have model predict mean and variance for Gaussians representing the ray pitch and yaw, then use a loss function which samples from the prediction to see if the actual ray is likely.
# Only downsides are that these will only produce unimodal distributions, but should help to cover spread due to pose uncertainty.

def common_calc_loss(output_class_sizes, loss_funcs, predictions, labels, sequence_lengths, annotations, reporting_func, temporal=True):
    unpacked_labels, unpacked_predictions = unpack_batch(labels, predictions, sequence_lengths)
    # print(unpacked_labels.shape, unpacked_predictions.shape)

    # We want the total loss for each 'head' of the output
    # We could weight each output if one is performing worse, but given we mirror the dataset, this should be fine.
    total_loss = None
    output_predictions = []
    output_labels = []
    output_start = 0

    # TODO adjust logic for non temporal models (no batches)

    batched_loss = torch.zeros((unpacked_labels.shape[0], len(output_class_sizes)), dtype=float)
    # print(f"batch loss shape: {batched_loss.shape}")
    for i, class_size in enumerate(output_class_sizes):
        output_end = output_start+class_size
        # print(f"Getting outputs from {output_start} - {output_end} for label with {class_size} classes")
        output_group = unpacked_predictions[..., output_start:output_end]
        # print(f"Extracted class data: {output_group.shape}")
        if class_size == 1:
            output_group = output_group.ravel() # remove output dim, as should only be 1D array
           
        i_loss = loss_funcs[i](output_group, unpacked_labels[:, i]) # should already be a long?
        batch_start_idx = 0
        for j in range(len(annotations)):
            batch_end_idx = batch_start_idx + (sequence_lengths[j] if sequence_lengths is not None else labels.shape[1])
            loss_weight = 1.
            match annotations[j][PointingDatasetBuilder.BEHAVIOUR_INFO][1]:
                case "OUTSTRETCHED":
                    loss_weight = 1.
                case "PROXIMAL":
                    loss_weight = 1.77849
                case _: # HipFire might be spelt different ways...
                    loss_weight = 1.55999

            j_loss = i_loss[batch_start_idx:batch_end_idx]*loss_weight
            batched_loss[batch_start_idx:batch_end_idx, i] = j_loss
            batch_start_idx = batch_end_idx
        
        if reporting_func is not None:
            output_predictions.append(output_group.cpu().numpy())
            output_labels.append(unpacked_labels[:, i].cpu().numpy())

        output_start = output_end

    # sum frames within each batch, then get the median, to reduce the impact of significant outliers.
    total_loss = batched_loss.sum(dim=1).mean()

    # If the reporting function is given, call it with the label, prediction, and annotations (should be already unbatched)
    if reporting_func is not None:
        unpacked_lengths = sequence_lengths.numpy() if sequence_lengths is not None else (np.zeros(len(annotations), dtype=int) + labels.shape[1])
        reporting_func(output_labels, output_predictions, unpacked_lengths.tolist(), annotations)

    return total_loss

class GraphPointingPrediction(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "window_size", "predicted_frames", "hidden_size", "output_channels", "output_distribution", "output_class_sizes", "mlp_hidden_size", "fusion_hidden_size", "learning_rate"])

    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate, learning_rate):    
        return [
            # parameter - ((sample_ranges), num_samples)
            ("window_size", lambda hp: 1),
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]),
            ("hidden_size", lambda hp: 2**(stats.randint(4,8).rvs())),
            ("mlp_hidden_size", lambda hp: 2**(stats.randint(4,8).rvs())),
            ("fusion_hidden_size", lambda hp: 2**(stats.randint(4,8).rvs())),
            ("learning_rate", lambda hp: learning_rate)
        ]
    
    def nan_strategy(self, input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)

    @property
    def packed(self):
        return False
    
    @property
    def built(self):
        return self._built
    
    def calc_loss(self, predictions, labels, sequence_lengths, annotations, reporting_func=None):
        return common_calc_loss(self._output_class_sizes, self._loss_funcs, predictions, labels, None, annotations, reporting_func, temporal=False)
    
    def from_hyperparams(self, **hyperparams):
        self._built = False
        self.optimiser = None
        invalid_params = []
        self.provided_keys = set()
        for k, v in hyperparams.items():
            if k in GraphPointingPrediction._ALLOWED_KEYS:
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

                    case "output_distribution":
                        self.__dict__[f"_{k}"] = v
                        if v:
                            self.__dict__[f"_output_channels"] = 4
                            self.__dict__[f"_output_class_sizes"] = [2,2]
                            # provide max_sigma if required.
                            # self.__dict__["_loss_funcs"] = [lambda p, l: negative_log_likelihood_loss(p, l, ), negative_log_likelihood_loss]
                            self.__dict__["_loss_funcs"] = [negative_log_likelihood_loss, negative_log_likelihood_loss]
                        else:
                            self.__dict__[f"_output_channels"] = 2
                            self.__dict__[f"_output_class_sizes"] = [1,1]
                            self.__dict__["_loss_funcs"] = [torch.nn.MSELoss(reduction='none'), torch.nn.MSELoss(reduction='none')]

                    case _:
                        self.__dict__[f"_{k}"] = v
                        self.provided_keys.add(f"_{k}")

            else:
                invalid_params.append(k)
        if len(invalid_params) > 0:
            print(f"Invalid parameters were given and ignored: {', '.join(invalid_params)}")
        # print(f"Using provided hyper-params: {self.provided_keys}")

    def __init__(self, output_distribution, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self.optimiser = None
        self._built = False
        self.name = "GNN"
        self.device = device
        self.dropout = dropout
        self.from_hyperparams(**({"output_distribution": output_distribution} | kwargs))

    def build_network(self, hyperparams = None):
        if hyperparams is not None:
            self.from_hyperparams(**hyperparams)
        print(f"Building from hyper-params: {self.provided_keys}")
        
        bio_feature_count = len(self._bio_feature_indices)

        self.gnn = SpatialGCN(hidden=self._hidden_size, device=self.device)        
        self.mlp = nn.Sequential([
            nn.Linear(bio_feature_count, self._mlp_hidden_size, device=self.device),
            nn.LeakyReLU(),
            nn.Linear(self._mlp_hidden_size, self._hidden_size, device=self.device)
        ])

        self.fusion = nn.Sequential([
            nn.Linear(self._hidden_size + self._hidden_size, self._fusion_hidden_size, device=self.device),
            nn.ReLU(),
            nn.Linear(self._fusion_hidden_size, self._output_channels, device=self.device)
        ])

        print(f"GNN Model")
        print(f"  | Possible Joints: {UPPER_BODY_SKELETON_JOINTS}")
        print(f"  | Model I/O       - In: (B x {self._input_size}), Out: ({self._output_channels})")
        print(f"  | GNN I/O         - In Channel: 3, Out: {self._hidden_size}")
        print(f"  | MLP I/O         - In Channel: {bio_feature_count}, Out: {self._hidden_size}")
        print(f"  | Fusion Head I/O - In Channel: ({self._hidden_size} x {self._hidden_size}), Out: ({self._output_channels})")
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
        
        pose = extract_pose_tensor(X, self._feature_indices, len(self._joints), temporal=False)
        print(f"  | Extracted Pose - {pose.shape}, expecting (B x J x 3)")
        h_skel = self.gnn(pose, self.edge_index)
        B, J, _ = pose.shape
        h_skel = h_skel.view(B, J, -1).mean(dim=1)

        bio  = X[..., self._bio_feature_indices]
        h_bio  = self.mlp(bio)

        h_fusion = torch.cat([h_skel, h_bio], dim=-1)

        return self.fusion(h_fusion)


class TemporalGraphPointingPrediction(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "window_size", "predicted_frames", "hidden_size", "channel_base", "kernel_size", "depth", "dilation_base", "dilation_base", "output_distribution", "output_channels", "output_class_sizes", "residual_blocks", "one_by_one_conv", "learning_rate"])

    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate, learning_rate):    
        window_lengths = np.linspace(10//sample_rate, 50//sample_rate, num=3, dtype=int) # pick between 0.1 - 0.5s for window size
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]), 
            ("window_size", lambda hp, win_lens=window_lengths: int(win_lens[stats.randint(0, len(win_lens)).rvs()])),
            ("predicted_frames", lambda hp: 1), # this is dependent on the window size...
            ("hidden_size", lambda hp: 2**(stats.randint(4,8).rvs())),
            # ("depth", lambda hp: stats.randint(2, 5).rvs()),
            # ("channel_base", lambda hp: 2**(stats.randint(6,9).rvs())),
            ("kernel_size", lambda hp: stats.randint(6, 24).rvs()),
            # ("dilation_base", lambda hp: stats.randint(2, 4).rvs()),
            ("learning_rate", lambda hp: learning_rate)
        ]
    
    def nan_strategy(self, input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)

    @property
    def packed(self):
        return False
    
    @property
    def built(self):
        return self._built
    
    def calc_loss(self, predictions, labels, sequence_lengths, annotations, reporting_func=None):
        return common_calc_loss(self._output_class_sizes, self._loss_funcs, predictions, labels, None, annotations, reporting_func)
    
    def from_hyperparams(self, **hyperparams):
        self._built = False
        self.optimiser = None
        invalid_params = []
        self.provided_keys = set()
        for k, v in hyperparams.items():
            if k in TemporalGraphPointingPrediction._ALLOWED_KEYS:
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

                    case "output_distribution":
                        self.__dict__[f"_{k}"] = v
                        if v:
                            self.__dict__[f"_output_channels"] = 4
                            self.__dict__[f"_output_class_sizes"] = [2,2]
                            self.__dict__["_loss_funcs"] = [negative_log_likelihood_loss, negative_log_likelihood_loss]
                        else:
                            self.__dict__[f"_output_channels"] = 2
                            self.__dict__[f"_output_class_sizes"] = [1,1]
                            self.__dict__["_loss_funcs"] = [torch.nn.MSELoss(reduction='none'), torch.nn.MSELoss(reduction='none')]

                    case _:
                        self.__dict__[f"_{k}"] = v
                        self.provided_keys.add(f"_{k}")

            else:
                invalid_params.append(k)
        if len(invalid_params) > 0:
            print(f"Invalid parameters were given and ignored: {', '.join(invalid_params)}")
        # print(f"Using provided hyper-params: {self.provided_keys}")

    def __init__(self, output_distribution, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self.optimiser = None
        self._built = False
        self.name = "ST-GCN"
        self.device = device
        self.dropout = dropout
        self.from_hyperparams(**({"output_distribution": output_distribution} | kwargs))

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
        bio  = bio.transpose(1,2)
        h_bio, padding_mask  = self.tcn(bio)

        return self.fusion(h_skel, h_bio.transpose(1,2))

class LSTMPointingPrediction(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "hidden_size", "lstm_layers", "fcn_layers", "fcn_width", "output_channels", "output_distribution", "learning_rate"])

    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate, learning_rate):    
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]), 
            # "hidden_size": sorted(prng.choice(np.arange(8, 64, dtype=int), size=8, replace=False).tolist(), reverse=True),
            ("hidden_size", lambda hp: 2**(stats.randint(3,8).rvs())),
            ("lstm_layers", lambda hp: stats.randint(1, 4).rvs()),
            ("fcn_width", lambda hp: 2**(stats.randint(3,7).rvs())),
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
            if k in LSTMPointingPrediction._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_distribution":
                        self.__dict__[f"_{k}"] = v
                        if v:
                            self.__dict__[f"_output_channels"] = 4
                            self.__dict__[f"_output_class_sizes"] = [2,2]
                            self.__dict__["_loss_funcs"] = [negative_log_likelihood_loss, negative_log_likelihood_loss]
                        else:
                            self.__dict__[f"_output_channels"] = 2
                            self.__dict__[f"_output_class_sizes"] = [1,1]
                            self.__dict__["_loss_funcs"] = [torch.nn.MSELoss(reduction='none'), torch.nn.MSELoss(reduction='none')]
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

        nn.init.constant_(self.fc.bias, -1.) # set to low constant to reduce chance of creating inf predictions
        nn.init.normal_(self.fc.weight, mean=0., std=0.02)

        self.fc = nn.Sequential([
            nn.Linear(self._hidden_size, self._fcn_width, device=self.device),
            nn.LeakyRelu(),
            nn.Linear(self._fcn_width, self._output_channels, device=self.device),
        ])
        
        self.optimiser = optim.RMSprop(self.parameters(), lr=self._learning_rate)
        self._built = True

    def __init__(self, output_distribution, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self.optimiser = None
        self._built = False
        self.window_size = None
        self.name = "LSTM"
        self.output_window_size = -1
        self.device = device
        self.dropout = dropout
        self.from_hyperparams(**{"output_distribution": output_distribution} | kwargs)

    def nan_strategy(self, input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: drop_nan(df, input_features, output_features, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)
        
    def forward(self, x, seq_lengths=None):
        assert self._built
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
        # print(f"LSTM output shape: {out.shape} - expect Batch x Channel x Dim")
        # out = self.act(out)
        # need to verify if this works if it is packed...
        # if outputting a distribution, ensure std.dev is > 0
        return out

class TCNPointingPrediction(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "window_size", "predicted_frames", "channel_base", "kernel_size", "depth", "dilation_base", "dilation_base", "output_distribution", "output_channels", "residual_blocks", "one_by_one_conv", "learning_rate"])
    
    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate, learning_rate):
        window_lengths = np.linspace(10//sample_rate, 50//sample_rate, num=3, dtype=int) # pick between 0.1 - 1s for window size
        prediction_lengths = lambda win_len: [win_len, win_len//2, 1][stats.randint(0, 3).rvs()] # whole, half frames, last frame
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(fl)).rvs()]), 
            ("window_size", lambda hp, win_lens=window_lengths: int(win_lens[stats.randint(0, len(win_lens)).rvs()])),
            ("predicted_frames", lambda hp, pl=prediction_lengths: 1 if hp["window_size"] < 3 else int(pl(hp["window_size"]))), # this is dependent on the window size...
            ("depth", lambda hp: stats.randint(2, 5).rvs()),
            ("channel_base", lambda hp: 2**(stats.randint(6,9).rvs())),
            ("kernel_size", lambda hp: stats.randint(6, 24).rvs()),
            ("dilation_base", lambda hp: stats.randint(2, 4).rvs()),
            ("learning_rate", lambda hp: learning_rate)
            # ("residual_blocks", lambda hp: False),
            # ("one_by_one_conv", lambda hp: False)
        ]
    
    def nan_strategy(self, input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)

    @property
    def packed(self):
        return False
    
    @property
    def built(self):
        return self._built
    
    def calc_loss(self, predictions, labels, sequence_lengths, annotations, reporting_func=None):
        return common_calc_loss(self._output_class_sizes, self._loss_funcs, predictions, labels, None, annotations, reporting_func)
    
    def from_hyperparams(self, **hyperparams):    
        self._built = False
        self.optimiser = None
        invalid_params = []
        for k, v in hyperparams.items():
            if k in TCNPointingPrediction._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_distribution":
                        self.__dict__[f"_{k}"] = v
                        if v:
                            self.__dict__[f"_output_channels"] = 4
                            self.__dict__[f"_output_class_sizes"] = [2,2]
                            self.__dict__["_loss_funcs"] = [negative_log_likelihood_loss, negative_log_likelihood_loss]
                        else:
                            self.__dict__[f"_output_channels"] = 2
                            self.__dict__[f"_output_class_sizes"] = [1,1]
                            self.__dict__["_loss_funcs"] = [torch.nn.MSELoss(reduction='none'), torch.nn.MSELoss(reduction='none')]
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
        for i in range(self._depth):
            dilation_size = self._dilation_base ** i
            padding = (self._kernel_size-1) * dilation_size
            layer_out = self._channel_base // int(np.abs(mid_layer - i)+1)# if i < depth else window_size
            print(f"Block-{i}, in_channels: {layer_in}, channel_base: {layer_out}, dilation: {dilation_size}, kernel: {self._kernel_size}, padding: {padding}")
            self.layers.append(TCNBlockLayer(layer_in, layer_out, self._kernel_size, stride=1, dilation=dilation_size,
                                     padding=padding, dropout=self.dropout, device=self.device))
            layer_in = layer_out
        # layers.append(nn.Conv1d(layer_out, layer_out, 1, device=device))
        print(f"Decoder - last_layer_channels: {layer_out}, output: ({self._predicted_frames}, {self._output_channels})")
        # decoder1 = nn.Linear(layer_out*self._window_size, layer_out, device=self.device)
        # nn.init.xavier_uniform_(decoder1.weight)
        # nn.init.zeros_(decoder1.bias)
        # self.decoder = nn.Linear(layer_out, self._output_channels, device=self.device)
        # nn.init.xavier_uniform_(self.decoder.weight)
        # nn.init.zeros_(self.decoder.bias)
        self.decoder = nn.Conv1d(layer_out, self._output_channels, kernel_size=1, device=self.device)
        nn.init.kaiming_normal_(self.decoder.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.decoder.bias)

        # self.decoder = nn.Sequential(nn.Flatten(), decoder1, decoder2, nn.Unflatten(1, (self._predicted_frames, self._output_channels))) #, nn.Softsign())
        # self.network = nn.Sequential(*layers)

        self.optimiser = optim.Adam(self.parameters(), lr=self._learning_rate)
        self._built = True

    def __init__(self, output_distribution, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self.optimiser = None
        self._built = False
        self.name = "TCN"
        self.device = device
        self.dropout = dropout
        self.from_hyperparams(**{"output_distribution": output_distribution} | kwargs)

    def forward(self, x, mask=None, features_first=False):
        assert self._built

        # print(f"Model Input Tensor shape: {x.shape}")
        if not features_first:
            x = x.transpose(1,2)
            # print(f"Transposed Model Input shape: {x.shape}")
        
        # TCN layers
        layer_out = x
        masked_out = mask
        for layer in self.layers:
            layer_out, masked_out = layer(layer_out, masked_out)
        # print(f"Blocks Output Tensor shape: {layer_out.shape}")
        # print(f"We expect a Batch x Channels x Time - Time should be '{self._window_size}'")

        # y = layer_out.transpose(1,2)
        # print(f"Transposed: {y.shape}")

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
# Initially just going to be average error to target position.

# Row Column # double check rows
TARGET_MAPPING = {
    "00": "TARGET_TOP_LEFTMOST",
    "10": "TARGET_MIDDLE_LEFTMOST",
    "20": "TARGET_BOTTOM_LEFTMOST",
    "01": "TARGET_TOP_LEFT",
    "11": "TARGET_MIDDLE_LEFT",
    "21": "TARGET_BOTTOM_LEFT",
    "02": "TARGET_TOP_CENTRE",
    "12": "TARGET_MIDDLE_CENTRE",
    "22": "TARGET_BOTTOM_CENTRE",
    "03": "TARGET_TOP_RIGHT",
    "13": "TARGET_MIDDLE_RIGHT",
    "23": "TARGET_BOTTOM_RIGHT",
    "04": "TARGET_TOP_RIGHTMOST",
    "14": "TARGET_MIDDLE_RIGHTMOST",
    "24": "TARGET_BOTTOM_RIGHTMOST"
}
TARGETS = list(TARGET_MAPPING.keys())

## Accuracy broken down by each target
def build_target_crosshairs(labels, predictions, sequence_lengths, annotations, target_crosshairs, behaviour_grouping=False):
    sequence_start = 0
    for i, annotation in enumerate(annotations):
        target = annotation[PointingDatasetBuilder.TARGET_INFO][:2]
        sequence_end = int(sequence_lengths[i])
        sequence_yaw_true = labels[0][sequence_start:sequence_end]
        sequence_yaw_pred = predictions[0][sequence_start:sequence_end]
        if sequence_yaw_pred.ndim > 1:
            sequence_yaw_pred = sequence_yaw_pred[:, 0]
        sequence_pitch_true = labels[1][sequence_start:sequence_end]
        sequence_pitch_pred = predictions[1][sequence_start:sequence_end]
        if sequence_pitch_pred.ndim > 1:
            sequence_pitch_pred = sequence_pitch_pred[:, 0]
        sequence_start = sequence_start + sequence_end

        # add the errors
        target_crosshairs[target][0]["OVERALL"]["YAW"].append(sequence_yaw_true - sequence_yaw_pred)
        target_crosshairs[target][0]["OVERALL"]["PITCH"].append(sequence_pitch_true - sequence_pitch_pred)

        if behaviour_grouping:
            group = target_crosshairs[target][1](annotation)
            target_crosshairs[target][0][group]["YAW"].append(sequence_yaw_true - sequence_yaw_pred)
            target_crosshairs[target][0][group]["PITCH"].append(sequence_pitch_true - sequence_pitch_pred)

def plot_target_crosshairs(plot_dir, idx, plots):
    if plot_dir is None:
        for t, (crosshairs, _) in plots.items():
            for k in crosshairs.keys():
                crosshairs[k]["YAW"] = []
                crosshairs[k]["PITCH"] = []
        return
    
    if not isdir(plot_dir):
        mkdir(plot_dir)
    
    behaviour_groupings = ["OVERALL", "HIPFIRE", "PROXIMAL", "OUTSTRETCHED"]

    behaviour_colours = plt.get_cmap("gist_rainbow", len(behaviour_groupings))
    behaviour_colours = {b: behaviour_colours(i) for i, b in enumerate(behaviour_groupings)}
    
    # Overall accuracy
    fig, ax = plt.subplots(figsize=(9,9))
    fig.suptitle("Average Model Accuracy")
    yaw_err = {}
    pitch_err = {}
    for t in plots.keys():
        for k in plots[t][0].keys():
            plot_behaviour = len(plots[t][0][k]["YAW"]) > 0
            if len(plots[t][0][k]["YAW"]) > 1:
                plots[t][0][k]["YAW"] = np.concatenate(plots[t][0][k]["YAW"], axis=None)
                plots[t][0][k]["PITCH"] = np.concatenate(plots[t][0][k]["PITCH"], axis=None)
            elif plot_behaviour:
                plots[t][0][k]["YAW"] = plots[t][0][k]["YAW"][0]
                plots[t][0][k]["PITCH"] = plots[t][0][k]["PITCH"][0]
            if plot_behaviour:
                yaw_err[k] = yaw_err.get(k, []) + [plots[t][0][k]["YAW"]]
                pitch_err[k] = pitch_err.get(k, []) + [plots[t][0][k]["PITCH"]]
    
    overall_stats = ["Behaviour,Yaw Error Mean,Yaw Error Standard Deviation,Pitch Error Mean,Pitch Error Standard Deviation"]
    for k in yaw_err.keys():
        if len(yaw_err[k]) > 1:
            yaw_err[k] = np.concatenate(yaw_err[k], axis=None)
            pitch_err[k] = np.concatenate(pitch_err[k], axis=None)
        elif len(yaw_err[k]) > 0:
            yaw_err[k] = yaw_err[k][0]
            pitch_err[k] = pitch_err[k][0]
        else:
            yaw_err[k] = np.array([])
            pitch_err[k] = np.array([])
        if yaw_err[k].shape[0] > 0:
            yaw_err_mean = np.nanmean(yaw_err[k])
            pitch_err_mean = np.nanmean(pitch_err[k])
            yaw_err_std = np.nanstd(yaw_err[k])
            pitch_err_std = np.nanstd(pitch_err[k])
            ax.errorbar(yaw_err_mean, pitch_err_mean, xerr=yaw_err_std, yerr=pitch_err_std, marker="^", capsize=3, label=k, color=behaviour_colours[k])
            ax.plot([0, yaw_err_mean], [0, pitch_err_mean], linestyle='--', color=behaviour_colours[k])
            overall_stats.append(f"{k},{yaw_err_mean:.4f},{yaw_err_std:.4f},{pitch_err_mean:.4f},{pitch_err_std:.4f}")
    ax.set_xlabel("YAW (°)")
    ax.set_ylabel("PITCH (°)")
    plt.setp(ax, xlim=(-90, 90), ylim=(-90, 90))
    
    # Log Stats
    with open(join(plot_dir, f"{idx}-OverallErrorStats.csv"), 'w') as overall_err_stats_file:
        overall_err_stats_file.write("\n".join(overall_stats))

    # setup clean legend
    lines_labels = [ax.get_legend_handles_labels() for ax in fig.axes]
    lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
    legend_artists = []
    legend_labels = []
    for x in behaviour_groupings:
        for handle, label in zip(lines, labels):
            if label == x:
                legend_artists.append(handle)
                legend_labels.append(x)
                break
    fig.legend(legend_artists, legend_labels)
    # Plot and Save
    fig.savefig(join(plot_dir, f"{idx}-AccuracyCrosshairs.png"))
    plt.close(fig)

    # Accuracy By Target
    target_stats = ["Target,Behaviour,Predicted Yaw Error Mean,Predicted Yaw Error Std.Dev.,Predicted Pitch Error Mean,Predicted Pitch Error Std.Dev.,Mean Predicted Target Yaw,Mean Predicted Target Pitch"]
    fig, ax = plt.subplots(figsize=(15,9))
    fig.suptitle("Average Model Accuracy")
    for t in plots.keys():
        target_pitch = (int(t[0]) * 25) - 25
        target_yaw = (int(t[1]) * 35) - 70
        ax.plot([target_yaw-2.5, target_yaw+2.5, target_yaw+2.5, target_yaw-2.5, target_yaw-2.5], [target_pitch-2.5, target_pitch-2.5, target_pitch+2.5, target_pitch+2.5, target_pitch-2.5], color="k")
        for k in plots[t][0].keys():
            plot_behaviour = len(plots[t][0][k]["YAW"]) > 0
            if plot_behaviour:
                predicted_yaw_err_mean = np.nanmean(plots[t][0][k]["YAW"])
                predicted_yaw_err_stddev = np.nanstd(plots[t][0][k]["YAW"])
                predicted_pitch_err_mean = np.nanmean(plots[t][0][k]["PITCH"])
                predicted_pitch_err_stddev = np.nanstd(plots[t][0][k]["PITCH"])

                mean_predicted_target_yaw = target_yaw + predicted_yaw_err_mean
                mean_predicted_target_pitch = target_pitch + predicted_pitch_err_mean

                ax.errorbar(mean_predicted_target_yaw, mean_predicted_target_pitch, xerr=predicted_yaw_err_stddev, yerr=predicted_pitch_err_stddev, capsize=3, label=k, color=behaviour_colours[k])
                ax.plot([target_yaw, mean_predicted_target_yaw], [target_pitch, mean_predicted_target_pitch], linestyle='--', color=behaviour_colours[k])

                target_stats.append(f"{t},{k},{predicted_yaw_err_mean:.4f},{predicted_yaw_err_stddev:.4f},{predicted_pitch_err_mean:.4f},{predicted_pitch_err_stddev:.4f},{mean_predicted_target_yaw:.4f},{mean_predicted_target_pitch:.4f}")
    ax.set_xlabel("YAW (°)")
    ax.set_ylabel("PITCH (°)")
    plt.setp(ax, xlim=(-90, 90), ylim=(-54, 54))
    
    # Log Stats
    with open(join(plot_dir, f"{idx}-TargetErrorStats.csv"), 'w') as target_err_stats_file:
        target_err_stats_file.write("\n".join(target_stats))

    # setup clean legend
    lines_labels = [ax.get_legend_handles_labels() for ax in fig.axes]
    lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
    legend_artists = []
    legend_labels = []
    for x in behaviour_groupings:
        for handle, label in zip(lines, labels):
            if label == x:
                legend_artists.append(handle)
                legend_labels.append(x)
                break
    fig.legend(legend_artists, legend_labels)

    # Plot and Save
    fig.savefig(join(plot_dir, f"{idx}-TargetAccuracyCrosshairs.png"))
    plt.close(fig)

# ## Accuracy broken down by behaviour
# def build_target_crosshairs(labels, predictions, sequence_lengths, annotations, target_crosshairs):
#     pass

# def plot_target_crosshairs(plot_dir, idx, plots):
#     pass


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
def main(checkpoint_dir: Path, sample_rate, architecture, expected_trial_length, input_feature_lists, output_feature_list, skip_training, checkpoint_path, args):
    print(f"{basename(checkpoint_dir)} (PID: {getpid()}) - {torch.cuda.is_available()}\n")
    
    trial_extraction_log_file = join(checkpoint_dir, "trial_extraction_logs.tsv")
    gap_fill_log_file = join(checkpoint_dir, "gap_fill_logs.tsv")
    dataset_builder_logfile = join(checkpoint_dir, "dataset_builder_logs.tsv")
    print(f"Please find logs at the following:\n\tTrial Feature Extraction logs: {trial_extraction_log_file}\n\tNaN resolution logs: {gap_fill_log_file}\n\tDataset Construction logs: {dataset_builder_logfile}\n")

    output_features = output_feature_list
    output_feature_class_sizes = None
    if isinstance(output_feature_list[0], tuple):
        output_features, output_feature_class_sizes = zip(*output_feature_list)
        output_features = list(output_features)
        output_feature_class_sizes = list(output_feature_class_sizes)

    trials = PointingDatasetBuilder.__fetchtrials__(
        args.training_data_dir, 
        restrictions = lambda _, trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT"
    )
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
    model_builder = None
    output_distribution = args.distribution
    match architecture:
        case "LSTM":
            model_builder = lambda: LSTMPointingPrediction(output_distribution)
        case "TCN":
            model_builder = lambda: TCNPointingPrediction(output_distribution)
        case "STGCN":
            model_builder = lambda: TemporalGraphPointingPrediction(output_distribution)
        case "GNN":
            model_builder = lambda: GraphPointingPrediction(output_distribution)
    
    if model_builder is not None:
        model = model_builder()

    def get_groups(a):
        match a.get(PointingDatasetBuilder.BEHAVIOUR_INFO, [None, None])[1]:
            case "HIPFIRE" | "HIP-FIRE":
                group = "HIPFIRE"
            case "PROXIMAL":
                group = "PROXIMAL"
            case "OUTSTRETCHED":
                group = "OUTSTRETCHED"
            case _:
                group = None
        return group

    target_crosshairs = {
        t: ({
            "OVERALL": {
                "YAW": [],
                "PITCH": []
            },
            "HIPFIRE": {
                "YAW": [],
                "PITCH": []
            },
            "PROXIMAL": {
                "YAW": [],
                "PITCH": []
            },
            "OUTSTRETCHED": {
                "YAW": [],
                "PITCH": []
            }
        }, get_groups) for t in TARGETS
    }

    report_func = (
        lambda plot_dir, idx, tc=target_crosshairs: plot_target_crosshairs(plot_dir, idx, tc),
        lambda labels, predictions, sequence_lengths, annotations, tc=target_crosshairs, bg=True: build_target_crosshairs(labels, predictions, sequence_lengths, annotations, target_crosshairs=tc, behaviour_grouping=bg),
    )

    frame_restrictions = lambda hp: PointingDatasetBuilder.PREDICT_HOLD if hp.get("predicted_frames", -1) > 0 else PointingDatasetBuilder.HOLD_ONLY
    # Perform parameter tuning, or load last hyper_params.
    hyperparams = halving_random_parameter_search(
        model, model_builder, args.training_data_dir, input_feature_lists, output_features, expected_trial_length, sample_rate, 
        checkpoint_dir, args.cache_limit, get_features, frame_restrictions, 
        report_func=report_func, trials=train_validate_trials, batch_size=args.batch_size, halving_rounds=args.halving_rounds, 
        max_dataset_ratio=args.halving_ratio, max_epoch_count=args.halving_epochs, halving_factor=args.halving_factor, 
        allow_padded_trials=args.padding_allowed, lr=args.learning_rate, overlapping=args.overlapping, omit_nearby_windows=False
    )
    
    input_features = hyperparams.get("input_features", input_feature_lists[0])
    print(f"  | Using {len(input_features)} input features")

    model.from_hyperparams(**hyperparams)
    model.build_network()
    optimiser = model.optimiser
    nan_strategy = model.nan_strategy(input_features, output_features, gap_fill_log_file, expected_trial_length)
    
    # dataset construction (dataframes are loaded lazily (only when needed) and cached (can limit number loaded, exchanging mem usage for CPU))
    sample_rate = sample_rate if sample_rate else 1
    data_cache = OrderedDict()
    print(f"  | Loading Training Data")
    train_dataset_builder = PointingDatasetBuilder(
        args.training_data_dir,
        data_cache,
        nan_strategy,
        lambda df, trial_key: get_features(df, input_features, output_features, hyperparams.get("window_size", expected_trial_length // sample_rate), hyperparams.get("predicted_frames", -1), cadence=sample_rate, log=(trial_extraction_log_file, trial_key)), 
        hyperparams.get("predicted_frames", -1), 
        hyperparams.get("window_size", -1), 
        args.cache_limit,
        allow_padded_trials=args.padding_allowed,
        overlapping=args.overlapping,
        omit_nearby_windows=False,
        frame_restrictions=frame_restrictions(hyperparams),
        sample_rate=sample_rate,
        trials=train_trials
    )
    with Progress(transient=True) as p_bar:
        train_dataset, train_dataset_breakdown, train_excluded_breakdown = train_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)

    print(f"  | Loading Validation Data")
    validate_dataset_builder = PointingDatasetBuilder(
        args.training_data_dir,
        data_cache,
        nan_strategy,
        lambda df, trial_key: get_features(df, input_features, output_features, hyperparams.get("window_size", expected_trial_length // sample_rate), hyperparams.get("predicted_frames", -1), cadence=sample_rate, log=(trial_extraction_log_file, trial_key)), 
        hyperparams.get("predicted_frames", -1), 
        hyperparams.get("window_size", -1), 
        args.cache_limit,
        allow_padded_trials=args.padding_allowed,
        overlapping=args.overlapping,
        omit_nearby_windows=False,
        frame_restrictions=frame_restrictions(hyperparams),
        sample_rate=sample_rate,
        trials=validate_trials
    )
    with Progress(transient=True) as p_bar:
        validate_dataset, validate_dataset_breakdown, validate_excluded_breakdown = validate_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)

    collate_func = lambda data_tuple: PointingDataset.collate(data_tuple, expected_trial_length//sample_rate, hyperparams.get("window_size", -1), hyperparams.get('predicted_frames', -1))
    train_loader = DataLoader(train_dataset, args.batch_size, sampler=torch.utils.data.SubsetRandomSampler(np.arange(len(train_dataset))), collate_fn=collate_func)
    validation_loader = DataLoader(validate_dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(np.arange(len(validate_dataset))), collate_fn=collate_func)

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
        with Progress() as p_bar:
            _, output_dir = train_model(model, (train_loader, validation_loader), optimiser, checkpoint_dir, epoch_count = epoch_count, last_checkpoint_path = checkpoint_path, plot_dir = checkpoint_dir, p_bar=p_bar, report_func=report_func, batch_err_log_dir=batch_err_log_path)
    else:
        output_dir = dirname(checkpoint_path)
        print("  | Skipping model training")

    print(f"  | Loading Testing Data")
    test_dataset_builder = PointingDatasetBuilder(
        args.training_data_dir,
        data_cache,
        nan_strategy,
        lambda df, trial_key: get_features(df, input_features, output_features, hyperparams.get("window_size", expected_trial_length // sample_rate), hyperparams.get("predicted_frames", -1), cadence=sample_rate, log=(trial_extraction_log_file, trial_key)), 
        hyperparams.get("predicted_frames", -1), 
        hyperparams.get("window_size", -1), 
        args.cache_limit,
        allow_padded_trials=args.padding_allowed,
        overlapping=args.overlapping,
        omit_nearby_windows=False,
        frame_restrictions=frame_restrictions(hyperparams),
        sample_rate=sample_rate,
        trials=test_trials
    )
    test_dataset = None
    with Progress(transient=True) as p_bar:
        test_dataset, test_dataset_breakdown, test_excluded_breakdown = test_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
    test_loader = DataLoader(test_dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(np.arange(len(test_dataset))), collate_fn=collate_func)

    model.eval()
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

            if model.packed:
                tprediction = model(tinputs, tseq_lengths)
            else:
                tprediction = model(tinputs)

            tloss = model.calc_loss(tprediction, tlabels, tseq_lengths if model.packed else None, annotations, report_func[1])
            running_tloss += tloss
            p_bar.advance(t_task, advance=1)

    report_func[0](output_dir, "Test")
    average_test_loss = running_tloss / (i+1)
    print(f"    | Loss - test: {average_test_loss:.6f}")
    open(join(output_dir, "TestLoss.csv"), 'w').write(f"Test,{average_test_loss}\n")
    

def process_args():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",   help="Path to directory containing training data.")
    parser.add_argument("-i", "--input_features",           type=Path, nargs="+",   help="Paths to files containing input features",        default=None)
    parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing output features",         default=None)
    parser.add_argument("-e", "--export_dir",               type=Path, nargs="?",   help="Path to directory to save checkpoints",           default=None)
    parser.add_argument("-s", "--split",                    type=int,  nargs="?",   help="Percentage of trials for testing.",              default=30)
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
    parser.add_argument("--gnn",                                                    help="Use GNN network",                               default=False, action='store_const', const=True)
    parser.add_argument("--distribution",                                           help="Predict distribution rather than point values",   default=False, action='store_const', const=True)
    parser.add_argument("--overlapping",                                            help="Use overlapping sliding windows",                 default=False, action='store_const', const=True)
    parser.add_argument("--resume",                                                 help="Pick-up from last run model",                     default=False, action='store_const', const=True)
    parser.add_argument("--checkpoint",                     type=Path, nargs="?",   help="Pick-up from a specific checkpoint",              default=None)
    parser.add_argument("--eval_only",                                              help="Load model provided with --checkpoint without continuing training and evaluate it.", default=False, action='store_const', const=True)
    args = parser.parse_args()

    checkpoint_dir = None
    checkpoint_path = None
    if args.checkpoint:
        if args.checkpoint.name.endswith(".pt") or args.checkpoint.name.endswith(".pt2"):
            print(f"Resuming Training from model provided @ {args.checkpoint}")
            checkpoint_path = args.checkpoint
            checkpoint_dir = checkpoint_path.parent
        else:
            print(f"Resuming Training from model parameter tuning @ {checkpoint_dir}")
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

    output_features = load_output_features(args.output_features, classification=False)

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
    elif args.gnn:
        architecture = "GNN"
    expected_trial_length = 450

    if checkpoint_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_dir = Path(join(args.export_dir, f'{timestamp}-{architecture}-Prediction'))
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
