## Util
from rich.progress import Progress
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, root_mean_squared_log_error
import math
import traceback
from pathlib import Path
from functools import reduce

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

# from torchsummary import summary

## Data
import json
from os.path import isfile, isdir, join, dirname, basename
from os import mkdir, listdir, remove
from collections import OrderedDict
import numpy as np
import pandas as pd
from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder

## Torch ML
### Model
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch.nn.utils import clip_grad_norm_
# from torch.autograd import set_detect_anomaly
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.optim as optim

### Util
class ModelKeys():
    EPOCH_NUM = "epoch"
    MODEL_WEIGHTS = "model_state_dict"
    OPTIMISER_STATE = "optimizer_state_dict"

EASY_NON_POINTING = set([
    "WAVE", 
    "CROSS-BODY-SHOULDER-STRETCH",
    "CIRCLE-CLOCKWISE",
    "CIRCLE-ANTICLOCKWISE",
    "DRAW-INFINITY",
    "ZIG-ZAG",
    "CLAP",
    "LIFT-ARMS"
])

HARD_NON_POINTING = set([
    "PUSH-OUT",
    "PULL-IN",
    "REACH-FOR-OBJECT"
])

class json_serialize(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def save_logs(log, level, msg):
    if log is not None:
        with open(log[0], 'a') as gap_fill_logs:
            gap_fill_logs.write(f"{level}\t{log[1]}\t{msg}\n")

### Dataset Util - Should be able to extract to core model tuning script
def unpack_batch(labels, predictions, sequence_lengths):
    # Expect data in format of B T C
    is_batched = len(labels.shape) == 3 # [Batch dim, Temporal dim, OutFeatures dim]
    # print(f"Unpacking {'batched ' if is_batched else ' '}data - labels: {labels.shape} - predictions: {predictions.shape}")
    # Extract only the frames which are associated to real input frames (e.g. not padded)
    unbatched_labels = labels
    unbatched_predictions = predictions

    # print(f" - Batched: {labels.shape}, {predictions.shape}")
    if is_batched:
        if sequence_lengths is not None:
            # if labels.shape[0] > 1:
            prediction_mask = torch.arange(predictions.size(1)).expand(len(sequence_lengths), predictions.size(1)) < sequence_lengths.unsqueeze(1)
            prediction_mask = prediction_mask.unsqueeze(-1).expand_as(predictions)
            unbatched_predictions = predictions[prediction_mask].view(-1, predictions.size(-1))  # Flatten outputs for loss calculation
            
            labels_mask = torch.arange(labels.size(1)).expand(len(sequence_lengths), labels.size(1)) < sequence_lengths.unsqueeze(1)
            labels_mask = labels_mask.unsqueeze(-1).expand_as(labels)
            unbatched_labels = labels[labels_mask].view(-1, labels.size(-1))

            # print(f"Flattened batch batch dimension and removed padding - labels: {unbatched_labels.shape} - predictions: {unbatched_predictions.shape}")
            # else: # not batched, for testing
            #     mask
            #     unbatched_predictions = predictions[:, :sequence_lengths[0], :].view(-1, predictions.size(-1))
            #     unbatched_labels = labels[:, :sequence_lengths[0], :].view(-1, unbatched_predictions.size(-1))
            #     print(f"Flattened single batch dimension and removed padding - labels: {unbatched_labels.shape} - predictions: {unbatched_predictions.shape}")
        else:
            # print("Expecting Data in shape [B, T, C]")
            # print(f"unbatching the labels: {labels.size(-1)}")
            unbatched_labels = labels.reshape(-1, labels.size(-1))
            # print(f"unbatching the predictions: {predictions.size(-1)}")
            unbatched_predictions = predictions.reshape(-1, predictions.size(-1))
            # print(f"Flattened batch dimension - labels: {unbatched_labels.shape} - predictions: {unbatched_predictions.shape}")
    else:
        if sequence_lengths is not None:
            unbatched_predictions = predictions[:sequence_lengths[0]]
            unbatched_labels = labels[:sequence_lengths[0]]
            # print(f"Removed padding - labels: {unbatched_labels.shape} - predictions: {unbatched_predictions.shape}")

    return unbatched_labels, unbatched_predictions

def pad_tailing(df, expected_sequence_length, index_cadence=1, dtype=np.float32):
    missing_rows = expected_sequence_length - df.shape[0]
    if expected_sequence_length < df.shape[0]:
        print(f"Somehow ended-up with a dataframe rows ({df.shape[0]}) exceeding the expected length ({expected_sequence_length})")
    if missing_rows == 0:
        return df
    missing_index = np.array([df.index[-1]+((i+1)*index_cadence) for i in range(missing_rows)], dtype=int)
    missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=dtype)
    missing_rows = pd.DataFrame(missing_rows, columns=df.columns, index=missing_index)
    df = pd.concat([df, missing_rows], axis=0)
    return df

def drop_nan(df, in_features, out_features, log, phase_frame_indices):
    features_in_dataset = [f for f in in_features if f in df]
    missing_features = list(set(in_features) - set(features_in_dataset))
    if len(missing_features) > 0:
        # input_frame = pad(input_frame, 1, missing_features)
        save_logs(log, "ERROR", f"Features are missing: {missing_features}")
        return None, phase_frame_indices
    
    # for each nan frame, we want to adjust the frame indices used in the dataset trial extraction.
    nan_index = df[features_in_dataset].isnull()
    nan_frames = np.any(nan_index, axis=1)
    
    nan_frame_count = np.sum(nan_frames)
    if nan_frame_count > 0:
        if nan_frame_count == df.shape[0]:
            save_logs(log, "ERROR", f"Dropped all frames ({nan_frame_count}) from the data frame as at least one feature is NaN: {df[features_in_dataset].columns[np.all(nan_index, axis=0)]}")
            return None, phase_frame_indices
        else:
            save_logs(log, "WARNING", f"Dropped {nan_frame_count} frames as they were nan - {df.index[nan_frames]}")

    # remove nan values
    non_nan_df = df.loc[~nan_frames, :]
    # if phase_frame_indices is not None:
    #     for k in phase_frame_indices.keys():
    #         phase_frame_indices[k] = phase_frame_indices[k] - np.sum(nan_frames[:phase_frame_indices[k]])
    
    return non_nan_df, phase_frame_indices

def fill_nan(df, in_features, out_features, expected_trial_length, log, phase_frame_indices):
    features_in_dataset = [f for f in in_features if f in df]
    missing_features = list(set(in_features) - set(features_in_dataset))

    # Fail if require feature is missing
    if len(missing_features) > 0:
        # input_frame = pad(input_frame, 1, missing_features)
        # print(f"Trial is missing features {log[1]}")
        save_logs(log, "ERROR", f"Features are missing: {missing_features}")
        return None, phase_frame_indices
    
    # Identify frames containing NaN values and attempt to perform a forward fill
    nan_index = df[features_in_dataset].isnull()
    nan_frames = []
    nan_cols = []
    if np.any(nan_index):
        nan_frames = df.index[np.any(nan_index, axis=1)]
        nan_cols = df[features_in_dataset].columns[nan_index.any()].tolist()
        df.loc[:, features_in_dataset] = df[features_in_dataset].ffill(axis=0, inplace=False).values
        save_logs(log, "WARNING", f"Fill Forward Performed - Filled Frames: {nan_frames}, Filled Columns: {nan_cols}")
    
    still_nan_index = np.any(df[features_in_dataset].isnull().values, axis=1)
    if np.any(still_nan_index):
        # We want to check if forward fill failed (first values were NaN), in which case we want to trim those frames
        nan_frame_count = np.sum(nan_frames)
        if nan_frame_count > 0:
            if nan_frame_count == df.shape[0]:
                save_logs(log, "ERROR", f"Dropped all frames ({nan_frame_count}) from the data frame as at least one feature is NaN: {df[features_in_dataset].columns[np.all(nan_index, axis=0)]}")
                return None, phase_frame_indices
        
        # If the frames within the gesture are not nan, then we can trim the leading NaN frames
        # if phase_frame_indices is not None:
        last_nan_frame_before_start = int(df.index[(still_nan_index & df.index[:]<phase_frame_indices[PointingDatasetBuilder.FIRST_GESTURE_FRAME])][-1])
        # We don't need to check frames after the gesture, as if these are NaN, then frames in the gesture are also NaN
        # first_nan_frame_after_end = df.index[(still_nan_index & df.index[:]>phase_frame_indices[PointingDatasetBuilder.LAST_GESTURE_FRAME])][-1]

        save_logs(log, "WARNING", f"{last_nan_frame_before_start} leading frames were still NaN after forward fill, dropping these.")
        # else:
        #     return 
        df = df.loc[last_nan_frame_before_start+1:, :]
        # if phase_frame_indices is not None:
        #     for k in phase_frame_indices.keys():
        #         phase_frame_indices[k] = phase_frame_indices[k] - last_nan_frame_before_start
    
    # If we are batching we want data to be padded to the same length, e.g. all sequences in the batch must have the same length
    # if df.shape[0] < expected_trial_length:
    #     prepadded_shape = df.shape[0]
    #     df = pad(df, expected_trial_length)
    #     save_logs(log, "WARNING", f"Trial data is padded (tail) from {prepadded_shape} to {df.shape}")
    
    return df, phase_frame_indices

### Plotting
def plot_halving_loss(iterations, cvloss, output_dir):
    fig, ax = plt.subplots(figsize=(16,9))        # tloss = tloss.groupby("Epoch")
    iteration_axis_labels = np.arange(iterations)

    for k in cvloss.keys():
        loss = cvloss[k]
        ax.plot(iteration_axis_labels, loss, label=str(k))

    ax.legend(title="Parameter Sample idx")
    ax.set_title(f"Cross Validation Loss for each sample during each halving iteration")
    ax.set_xlabel("Halving Iteration")
    ax.set_ylabel("Cross Validation Loss")

    fig.savefig(join(output_dir, f"Losses.png"))
    plt.close(fig)

def plot_stats(cms, tloss, vloss, output_dir):
    ## Plotting confusion matrix
    cols = len(cms)
    if tloss is not None and vloss is not None:
        cols += 2

    fig, axes = plt.subplots(ncols=cols, figsize=(16,9))
    fig.suptitle("Model Performance")
    
    for i, k in enumerate(cms.keys()):
        err = root_mean_squared_log_error(cms[k]["ACTUAL"], cms[k]["PREDICTION"])
        axes[i].text(0, 0, f"{err}mm(log)", size="large")
        axes[i].set_title(f"{k} Root Mean Squared Log Error")

    fig.savefig(join(output_dir, f"ModelErrors.png"))

    if tloss is not None and vloss is not None:
        # tloss = tloss.groupby("Epoch")
        batch_count = tloss["Batch"].unique().shape[0]
        tloss["Label"] = tloss.apply(lambda row: row["Batch"]+(int(row["Epoch"][1:])*(batch_count*100)), axis=1).values
        # for e, l in tloss:
        #     batches.append(np.array([f"{e}_{b}" for b in l["Batch"].values.tolist()]))
        #     losses.append(l["Loss"].values)
        #     if batch_count == 0:
        #         batch_count = l.shape[0]
        # batches = np.concatenate(batches)
        # losses = np.concatenate(losses)
        # print(batches, losses)
        axes[cols-2].plot(tloss["Label"].values, tloss["Loss"].values)
        axes[cols-2].set_title(f"Training loss per 100 batches (n={batch_count} per epoch)")
        axes[cols-2].set_xlabel("Batch")
        axes[cols-2].set_ylabel("Loss")

        axes[cols-1].plot(vloss["Epoch"].values, vloss["Loss"])
        axes[cols-1].set_title("Validation loss per Epoch")
        axes[cols-1].set_xlabel("Epoch")
        axes[cols-1].set_ylabel("Loss")
    fig.savefig(join(output_dir, f"Losses.png"))
    plt.close(fig)

### Model
## TCN
def masked_global_average_pooling(features, mask):
    """
    features: [B, C, T]
    mask:     [B, 1, T]  with 1=valid, 0=invalid
    """
    masked = features * mask          # [B, C, T]
    summed = masked.sum(dim=-1)       # [B, C]
    count = mask.sum(dim=-1).clamp_min(1e-8)  # [B, 1]
    return summed / count             # [B, C]

def masked_tcn_output(model_output, mask, receptive_field, predicted_frames):
    """
    features: [B, C, T]
    tcn_mask: [B, 1, T]
    receptive_field: integer for the TCN (how far back each frame depends on.)

    returns: pooled features for last N frames: [B, C, N]
    """
    B, C, T = model_output.shape

    out_indices = list(range(T-predicted_frames, T))
    pooled = []

    for t in out_indices:
        # Valid region for this output timestep:
        start = max(0, t - (receptive_field - 1))
        end   = t + 1  # inclusive in slicing logic
        
        # Build mask selecting only the RF for this timestep
        rf_mask = torch.zeros_like(mask)
        rf_mask[:,:,start:end] = 1.0
        
        # Intersect with the propagated TCN mask
        final_mask = rf_mask * mask
        
        pooled.append(
            masked_global_average_pooling(model_output, final_mask)
        )
    
    # Shape: list of [B, C] → [B, C, N]
    return torch.stack(pooled, dim=-1)

# derived from https://www.kaggle.com/code/ceshine/pytorch-temporal-convolutional-networks
class TCNBlockLayer(nn.Module):
    '''
    in_channels: number of features input to the layer.
    out_channels: number channels to feed into next layer.
    kernel_size: size of convolution kernel ()
    '''
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout = 0.3, device='cuda'):
        super().__init__()
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = torch.nn.ZeroPad1d((padding, 0))
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, 0, dilation, device=device)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride, 0, dilation, device=device)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        # self.net = nn.Sequential(self.relu, self.dropout, self.pad, self.conv2, self.relu, self.dropout)
        self.register_buffer(
            "mask_kernel",
            torch.ones(1, 1, kernel_size, dtype=torch.float32)
        )

        self.init_weights()
        # self.downsample = nn.Conv1d(in_channels, out_channels, 1, device=device) if in_channels != out_channels else None
        print(f"L1: ({in_channels}, {out_channels}), L2: ({out_channels}, {out_channels})")

    def init_weights(self):
        nn.init.xavier_uniform_(self.conv1.weight)
        if self.conv1.bias is not None:
            nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_uniform_(self.conv2.weight, nonlinearity='relu')
        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)
        
    def unmasked_conv(self, conv, x):
        padded_x = self.pad(x)

        y = conv(padded_x)
        y = self.relu(y)
        y = self.dropout(y)

        return y

    def masked_conv(self, conv, mask, x):
        padded_x = self.pad(x)
        padded_mask = self.pad(mask)
        padded_x = padded_x * padded_mask

        y = conv(padded_x)
        out_mask = F.conv1d(mask, self.mask_kernel, stride=self.stride, padding=0, dilation=self.dilation)

        full = float(self.kernel_size)
        y = y * (full / out_mask.clamp_min(1e-8))
        out_mask = (out_mask >= full - 1e-6).float()
        
        y = self.relu(y)
        y = self.dropout(y)

        return y, out_mask

    def forward(self, x, mask=None):
        if mask is not None:
            first_conv, m = self.masked_conv(self.conv1, x, mask)
            second_conv, m = self.masked_conv(self.conv2, first_conv, m)
            # print(f"Block TCN Tensor shape: {x.shape}")
            out = (second_conv.unsqueeze(-1)).squeeze(-1)
        # out = self.net(x)
        # res = x if self.downsample is None else self.downsample(x)

            out = (out * m) + (x * m)
        
            return out, m
        else:
            first_conv = self.unmasked_conv(self.conv1, x)
            second_conv = self.unmasked_conv(self.conv2, first_conv)
            # print(f"Block TCN Tensor shape: {x.shape}")
            out = (second_conv.unsqueeze(-1)).squeeze(-1)
            return out, None

## ST-GCN
# Due to the torso being omitted, we add edges to the head, as these are expressed relative to the torso
UPPER_BODY_SKELETON_EDGES = [
    ("HEAD", "CYCLOPS"),
    ("HEAD", "CHIN"),
    ("HEAD", "LEFT_SHOULDER"),
    ("LEFT_SHOULDER", "LEFT_ELBOW"),
    ("LEFT_ELBOW", "LEFT_HAND"),
    ("LEFT_HAND", "LEFT_INDEX_BASE"),
    ("LEFT_INDEX_BASE", "LEFT_INDEX_TIP"),
    ("LEFT_HAND", "LEFT_PINKY_BASE"),
    ("LEFT_PINKY_BASE", "LEFT_PINKY_TIP"),
    ("HEAD", "RIGHT_SHOULDER"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW"),
    ("RIGHT_ELBOW", "RIGHT_HAND"),
    ("RIGHT_HAND", "RIGHT_INDEX_BASE"),
    ("RIGHT_INDEX_BASE", "RIGHT_INDEX_TIP"),
    ("RIGHT_HAND", "RIGHT_PINKY_BASE"),
    ("RIGHT_PINKY_BASE", "RIGHT_PINKY_TIP"),
    ("HEAD", "PELVIS"),
]

UPPER_BODY_SKELETON_JOINTS = reduce(lambda acc, edge: acc | set(edge), UPPER_BODY_SKELETON_EDGES, set())

def extract_pose_tensor(X: np.ndarray, feature_indices, num_joints, temporal=True):
    """
    X: [B, T, F] o [B, F]
    return: [B, T, J, 3] or [B, J, 3]
    """

    if temporal:
        if X.ndim > 2:
            B, T, _ = X.shape
            pose = X[..., feature_indices]          # [B, T, J*3]
            pose = pose.view(B, T, num_joints, 3)
        else:
            T, _ = X.shape
            pose = X[..., feature_indices]          # [T, J*3]
            pose = pose.view(T, num_joints, 3)
    else:
        if X.ndim > 1:
            B, _ = X.shape
            pose = X[..., feature_indices]          # [B, J*3]
            pose = pose.view(B, num_joints, 3)
        else:
            pose = X[feature_indices]               # [J*3]
            pose = pose.view(num_joints, 3)
    return pose

class SpatialGCN(nn.Module):
    def __init__(self, in_ch, out_ch, device='cuda'):
        super().__init__()
        self.device = device
        self.gcn = GCNConv(in_ch, out_ch)
        self.gcn.to(self.device)
        self.bn = nn.BatchNorm1d(out_ch, device=self.device)

    def forward(self, x, edge_index):
        x = self.gcn(x, edge_index)
        x = self.bn(x)
        return torch.relu(x)
    
class STGCN(nn.Module):
    def __init__(self, in_ch=3, hidden=64, device='cuda'):
        super().__init__()
        self.device = device
        self.gcn1 = SpatialGCN(in_ch, hidden, device=self.device)
        self.gcn2 = SpatialGCN(hidden, hidden, device=self.device)

        self.tcn = nn.Conv2d(
            hidden, hidden,
            kernel_size=(3, 1),
            padding=(1, 0), 
            device=self.device
        )

    def forward(self, pose, edge_index):
        """
        pose: [B, T, J, 3]
        return: [B, T, hidden]
        """
        if len(pose.shape) > 3:
            B, T, J, _ = pose.shape

            # Flatten batch*time for spatial GCN
            x = pose.reshape(B*T*J, -1)

            x = self.gcn1(x, edge_index)
            x = self.gcn2(x, edge_index)

            # [B, T, J, C]
            x = x.view(B, T, J, -1)

            # Temporal conv
            x = x.permute(0, 3, 1, 2)      # [B, C, T, J]
            x = self.tcn(x)
            x = x.permute(0, 2, 3, 1)      # [B, T, J, C]

            # Pool joints
            return x.mean(dim=2)
        else:
            T, J, _ = pose.shape

            # Flatten batch*time for spatial GCN
            x = pose.reshape(T*J, -1)

            x = self.gcn1(x, edge_index)
            x = self.gcn2(x, edge_index)

            # [T, J, C]
            x = x.view(T, J, -1)

            # Temporal conv
            x = x.permute(2, 0, 1)      # [C, T, J]
            x = self.tcn(x)
            x = x.permute(1, 2, 0)      # [T, J, C]

            # Pool joints
            return x.mean(dim=1)
    
class STGCNTCNFusionHead(nn.Module):
    def __init__(self, skel_dim, bio_dim, num_classes, predicted_frames=-1, device='cuda'):
        super().__init__()
        self.device = device
        self.predicted_frames = predicted_frames
        self.head = nn.Sequential(
            nn.Linear(skel_dim + bio_dim, 128, device=self.device),
            nn.ReLU(),
            nn.Linear(128, num_classes, device=self.device)
        )

    def forward(self, h_skel, h_bio):
        """
        h_*: [B, T, C]
        """
        h = torch.cat([h_skel, h_bio], dim=-1)

        if self.predicted_frames > 0:
            if len(h_skel.shape) > 2:
                h = h[:, -self.predicted_frames:]
            else:
                h = h[-self.predicted_frames:]

        return self.head(h)       # [B, T', num_classes]

### Training
## Training Util
def negative_log_likelihood_loss(predictions, labels, max_sigma=10):
    mean = predictions[..., 0]
    
    # std.dev. for yaw and pitch
    # need to clone to avoid softplus interfering with backpropogation
    sigma = predictions[..., 1].clone()
    # sigma = (sigma + 180) / 360

    # ensure std.dev is > 0
    sigma = F.softplus(sigma) + 1e-5
    # ensure not 0 (or too close to 0)
    sigma = torch.clamp(sigma, min=1e-6, max=max_sigma)
    
    normals = torch.distributions.Normal(mean, sigma)
    return -normals.log_prob(labels)

def load_input_features(input_feature_list_paths, recurrent_model = False):
    def load_features_from_list(feature_list_path):
        input_features = []
        if isfile(feature_list_path):
            with open(feature_list_path, 'r') as input_features_file:
                for line in input_features_file:
                    if not recurrent_model and ("Frame" in line or "Time" in line): # don't want time as input to non-recurrent models
                        continue
                    input_features.append(line.rstrip("\n"))
        if len(input_features) > 0:
            input_feature_lists.append(input_features)
        return input_features

    input_feature_lists = []
    if input_feature_list_paths:
        if isinstance(input_feature_list_paths, list):
            for feature_list_path in input_feature_list_paths:
                input_feature_lists.append(load_features_from_list(feature_list_path))
        else:
            input_feature_lists = load_features_from_list(input_feature_list_paths)

    return input_feature_lists

def load_output_features(output_feature_list_paths, classification=False):
    output_features = []
    print("Fetching Output Features")
    if output_feature_list_paths:
        if isfile(output_feature_list_paths):
            with open(output_feature_list_paths, 'r') as output_features_file:
                for line in output_features_file:
                    output_feature = line.rstrip("\n")
                    if classification:
                        output_feature, class_count = output_feature.split(":")
                        class_count = class_count.split(",")
                        output_feature = (output_feature, int(class_count[0]), [float(x) for x in class_count[1:]])
                        print(f"  | Loaded Label {output_feature[0]} with {output_feature[1]} classes and class weights: {output_feature[2]}")
                    else:
                        print(f"  | Loaded Regression Feature: {output_feature}")
                    output_features.append(output_feature)
        else:
            print("Unable to locate output features file")
    return output_features

## Parameter Tuning
def halving_random_parameter_search(
    model, model_builder, training_data_dirs, input_feature_lists, output_features, expected_trial_length,
    sample_rate, checkpoint_dir, cache_limit, feature_extractor, frame_restrictions, report_func=(None, None),
    trials=None, batch_size=128, halving_rounds = 5, max_dataset_ratio=0.4, max_epoch_count=10, halving_factor=1.5, 
    allow_padded_trials=False, epsilon=5e-3, lr=2e-3, overlapping=False, omit_nearby_windows=True
):
    model_tuning_dir = join(checkpoint_dir, "Tuning")
    if not isdir(model_tuning_dir):
        mkdir(model_tuning_dir)

    feature_processing_log_file = join(model_tuning_dir, "trial_extraction_logs")
    gap_filling_log_file = join(model_tuning_dir, "gap_filling_logs")
    dataset_builder_log_file = join(model_tuning_dir, "dataset_builder_logs")
    print(f"Model Parameter Tuning logs can be found: {model_tuning_dir}")
    print(f"\tTrial Feature Extraction logs: {feature_processing_log_file}\n\tNaN resolution logs: {gap_filling_log_file}\n\tDataset Construction logs: {dataset_builder_log_file}\n")

    dataset_parameter_keys = set(["input_features", "sample_rate", "output_features", "window_size", "predicted_frames"])

    def calculate_budget(sample_count):
        final_training_budget = max_dataset_ratio
        budget = [(final_training_budget, max_epoch_count)]
        rounds = math.floor(math.log2(sample_count))+1
        for _ in range(2, rounds):
            budget.append((budget[-1][0] / halving_factor, max_epoch_count))

        budget.reverse()

        return budget

    # sort functions for ordering the samples to reduce dataset reloading
    def input_feature_sorting(samples: list, indices): # for lstms (don't use windows)
        return sorted(indices, key=lambda x: samples[x]["input_features"], reverse=True)
    def input_output_feature_sorting(samples: list, indices):# for tcns (require window input and output)
        return sorted(indices, key=lambda x: (samples[x]["input_features"], samples[x]["window_size"], samples[x]["predicted_frames"]), reverse=True)

    # TODO: potentially adjust budget to produce dataset size and epoch count pairs, rather than just halving the dataset size
    #   We can then limit to only 25% of data, but just increase epoch count after certain point, ensuring a minimum 5% dataset count.
    def sample_hyperparameters(halving_rounds):
        parameter_grid = model.get_hyperparameter_grid(input_feature_lists, expected_trial_length, sample_rate, lr)
        
        if halving_rounds < 1:
            halving_rounds = 1
        
        # Get Samples:
        samples = []
        initial_sample_count = 2**halving_rounds
        for idx in range(initial_sample_count):
            grid_sample = {}
            
            # due to some parameters being dependent on others (such as output frames being limited by input size) we run linearly
            for parameter, parameter_sampler in parameter_grid:
                grid_sample[parameter] = parameter_sampler(grid_sample)

            if grid_sample in samples:
                print(f"Skipping sample {idx} as we have already sampled the set of parameters.")
                continue
            samples.append(grid_sample.copy())
        
        # Calculate Budget
        budget = calculate_budget(len(samples))
        indices = list(x for x in range(len(samples)))

        # sample (params), indices, budget
        return samples, indices, budget
    
    # for a given grid of samples, run leave n out cross validation for each sample
    def search_halving_grid(grid, sample_indices, halving_iteration, dataset_limit, epoch_count):
        def process_lpocv_fold(fold_idx, hp, train_indices, validate_indices, fields, collate_func, queue, p_bar):
            try:
                fold_model = model_builder()
                fold_model.from_hyperparams(**hp)
                fold_model.build_network()
                fold_optimiser = fold_model.optimiser
                train_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices), collate_fn=collate_func)
                validate_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(validate_indices), collate_fn=collate_func)
                v_loss, _ = train_model(fold_model, (train_dataset, validate_dataset), fold_optimiser, None, epoch_count, p_bar=p_bar, epsilon = epsilon, patience=3, report_func=(None,None), batch_err_log_dir=None, fold_idx=fold_idx)
                queue.put((fold_idx, v_loss, (fold_model, validate_dataset)))
            except Exception as e:
                queue.put((fold_idx, None, e))

        previous_hp = {}
        dataset = None
        grid_name = f"{halving_iteration}-halving"
        halving_logs_path = join(model_tuning_dir, f"{grid_name}.log")
        report_path = join(model_tuning_dir, f"{grid_name}-report")
        last_grid_idx = 0
        best_loss = 1_000_000
        hpg_logs = []
        skipped = True

        if isfile(halving_logs_path):
            hpg_logs = pd.read_csv(halving_logs_path, names=["parameter_idx", "vloss"], dtype={"parameter_idx": int, "vloss": float})
            best_loss = np.nanmin(hpg_logs["vloss"].values)
            last_grid_idx = hpg_logs.shape[0]
            hpg_logs = hpg_logs.values.tolist()
            print(f"    | {grid_name} processing previously attempted ({last_grid_idx} iteration/s)")

        for hpg_idx in sample_indices[last_grid_idx:]:
            skipped = False
            hp = grid[hpg_idx]
            hp_string = '\n      | '.join([f'{k} - {v if k != "input_features" else len(v)}' for k, v in hp.items()])
            print(f"    | HyperParams-{hpg_idx}\n      | {hp_string}")
            # to reduce logs, especially when the process is going to fail, clear the last set of logs that were written for the current halving iteration
            nan_strategy_error_path = f"{gap_filling_log_file}-{halving_iteration}.tsv"
            if isfile(nan_strategy_error_path):
                open(nan_strategy_error_path, 'w').close()
            nan_strategy = model.nan_strategy(hp["input_features"], output_features, nan_strategy_error_path, expected_trial_length)

            # Avoid reloading the cached data if the dataset i/o hasn't changed.
            different_params = [k for k in dataset_parameter_keys if k not in previous_hp or hp[k] != previous_hp[k]]
            if len(different_params) > 0:
                data_cache = OrderedDict()
                dataset = None # clear reference to last dataset, as to drop the old trial cache
                feature_extraction_error_path = f"{feature_processing_log_file}-{halving_iteration}-{hpg_idx}.tsv"
                # to reduce logs, especially when the process is going to fail, clear the last set of logs that were written for the current halving iteration
                if isfile(feature_extraction_error_path):
                    open(feature_extraction_error_path, 'w').close()
                dataset_builder = PointingDatasetBuilder(
                    training_data_dirs, 
                    data_cache,
                    nan_strategy,
                    lambda df, trial_key: feature_extractor(df, hp["input_features"], output_features, hp.get("window_size", expected_trial_length // sample_rate) if allow_padded_trials else None, hp.get("predicted_frames", -1), cadence=sample_rate, log=(feature_extraction_error_path, trial_key)), 
                    hp.get("predicted_frames", -1), 
                    hp.get("window_size", -1),
                    cache_limit,
                    allow_padded_trials=allow_padded_trials,
                    frame_restrictions=frame_restrictions(hp),
                    overlapping=overlapping,
                    omit_nearby_windows=omit_nearby_windows,
                    sample_rate=sample_rate,
                    trials=trials
                )
                print(f"    | Building Dataset with new parameters.")
                
                with Progress() as p_bar:
                    dataset, dataset_breakdown, excluded_breakdown = dataset_builder.build(progress_bar=p_bar, log_file=f"{dataset_builder_log_file}-{halving_iteration}-{hpg_idx}.tsv")
            else:
                print(f"    | Reusing dataset as no relevant parameters adjusted.")
            previous_hp = {**hp}

            print(f"    | Splitting Dataset for Leave N Out Cross Validation.")
            with Progress(expand=True, transient=True) as p_bar:
                cv_folds = dataset.nested_leavepout_split(
                    3, 
                    lambda a: a[PointingDatasetBuilder.DATASET_ID],
                    lambda a: a[PointingDatasetBuilder.PARTICIPANT],
                    (dataset_limit, lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1]),
                    log_file=f"{dataset_builder_log_file}-{halving_iteration}-{hpg_idx}.tsv",
                    p_bar=p_bar
                )

            lpocv_queue = Queue()
            cv_losses = []
            collate_func = lambda data_tuple: PointingDataset.collate(data_tuple, expected_trial_length//sample_rate, hp.get("window_size", -1), hp.get("predicted_frames", -1))
            with ThreadPoolExecutor(max_workers=6) as executor, Progress(transient=True) as p_bar:
                futures = [
                    executor.submit(process_lpocv_fold, fold_idx, hp, train_indices, validate_indices, fields, collate_func, lpocv_queue, p_bar)
                    for fold_idx, (train_indices, validate_indices, fields) in enumerate(cv_folds)
                ]
            
                for future in as_completed(futures):
                    while not lpocv_queue.empty():
                        fold_idx, fold_loss, model_or_exception = lpocv_queue.get()
                        if fold_loss is None:
                            print(f"LPOCV Fold {fold_idx} could not be performed:\n{''.join(traceback.format_exception(model_or_exception))}")
                        else:
                            cv_losses.append(fold_loss)
                            fold_model, dataloader = model_or_exception
                            fold_model.eval()
                            with torch.no_grad():
                                v_task = p_bar.add_task(f"    | Evaluating LPOCV({fold_idx}) Model On Validation Data.", total=len(cv_folds[fold_idx]))
                                if report_func[0] is not None:
                                    report_func[0](None, None)
                                train_indices, validate_indices, fields = cv_folds[fold_idx]
                                for i, (vinputs, vlabels, vseq_lengths, vannotations, vdropped) in enumerate(dataloader):
                                    if len(vdropped) > 0:
                                        print(f"{len(vdropped)} trials were dropped from the batch, check logs for cause - {vdropped}")

                                    vinputs = vinputs.to("cuda:0")
                                    vlabels = vlabels.to("cuda:0")

                                    if fold_model.packed:
                                        vprediction = fold_model(vinputs, vseq_lengths)
                                    else:
                                        vprediction = fold_model(vinputs)

                                    _vloss = fold_model.calc_loss(vprediction, vlabels, vseq_lengths if fold_model.packed else None, vannotations, report_func[1])
                                    p_bar.advance(v_task)
                                p_bar.remove_task(v_task)
                                if report_func[0] is not None:
                                    report_func[0](report_path, f"LNOCVFold-{fold_idx}")

            # for i, (train_indices, validate_indices, fields) in enumerate(cv_folds):
            #     print(f"    |\n    | Leave N Out Fold {i+1} / {len(cv_folds)} (T:{train_indices.shape[0]}, V:{validate_indices.shape[0]})\n      | {fields}")
            #     # update the model to use the new parameters
            #     model.from_hyperparams(**hp)
            #     model.build_network()
            #     optimiser = model.optimiser
            #     train_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices), collate_fn=collate_func)
            #     validate_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(validate_indices), collate_fn=collate_func)
            #     batch_error_log_path = join(model_tuning_dir, f"{halving_iteration}-{hpg_idx}_")
            #     # print(train_dataset.dataset[0])
            #     v_loss, _ = train_model(model, (train_dataset, validate_dataset), optimiser, None, epoch_count, epsilon = epsilon, patience=3, report_func=report_func, batch_err_log_dir=batch_error_log_path)
            #     cv_losses.append(v_loss)

            #     if report_func[0] is not None:
            #         report_func[0](report_path, f"LNOCVFold-{i}")
            avg_cv_loss = np.nanmean(cv_losses)
            hpg_logs.append([hpg_idx, avg_cv_loss])
            with open(halving_logs_path, 'a') as hpg_log_file:
                hpg_log_file.write(f"{hpg_idx},{avg_cv_loss}\n")

            if avg_cv_loss < best_loss:
                print(f"    | New Optimal {grid_name} Identified (Last Best: {best_loss:.4f} Vs New Best: {avg_cv_loss:.4f})")
                feature_file  = join(checkpoint_dir, f"{grid_name}.json")
                best_loss = avg_cv_loss
                with open(feature_file , 'w') as hpf:
                    json.dump(hp, hpf)
        
        return hpg_logs, skipped

    hyperparams_path = join(checkpoint_dir, "hyperparams.json")
    hpg_path = join(checkpoint_dir, "hyperparam_grid.json")

    # check to see if this has already been performed, e.g. if resuming from a terminated session
    if isfile(hyperparams_path):
        hyperparams = None
        try:
            with open(hyperparams_path, 'r') as hyperparams_file:
                hyperparams = json.load(hyperparams_file)
        except Exception as e:
            print(f"Failed to load hyperparams from: {hyperparams_path} - {''.join(traceback.format_exception(e))}")
        
        return hyperparams
        
    samples = None
    sample_indices = None
    if isfile(hpg_path):
        with open(hpg_path, 'r') as hpg_file:
            print(f"Loading previous parameter samples from: {hpg_path}")
            samples = json.load(hpg_file)
            sample_indices = list(x for x in range(len(samples)))
            budget = calculate_budget(len(samples))
    
    if samples is None:
        print(f"No previous samples found/loaded, generating parameter samples for {halving_rounds} halving rounds.")
        samples, sample_indices, budget = sample_hyperparameters(halving_rounds)
        with open(hpg_path, 'w') as hpg_file:
            json.dump(samples, hpg_file, cls=json_serialize)
    
    print(f"Computed budget: {', '.join([f'{i+1}-{b}' for i, b in enumerate(budget)])}")
    
    halving_losses = {k: np.zeros(len(budget)) + np.nan for k in sample_indices}
    skipped=True
    for idx, (dataset_size, epoch_count) in enumerate(budget):
        if len(sample_indices) < 2:
            print(f"Somehow ended-up with only one sample, skipping halving iteration {idx}")
            break
        sample_indices = input_output_feature_sorting(samples, sample_indices) if "predicted_frames" in samples[0] else input_feature_sorting(samples, sample_indices)
        print(f"Current Halving Samples: {sample_indices}")
        cv_losses, skipped = search_halving_grid(samples, sample_indices, idx, dataset_size, epoch_count)
        for k, cv in cv_losses:
            halving_losses[k][idx] = cv

        cv_losses = sorted(cv_losses, key=lambda x: x[1])
        halfway_idx = len(cv_losses) // 2
        sample_indices = [int(k) for k, cvl in cv_losses[:halfway_idx]]

    if not skipped:
        plot_halving_loss(len(budget), halving_losses, model_tuning_dir)
    
    best_parameter_sample = samples[sample_indices[0]]
    print(f"Halving Random Grid Search parameter tuning found the below parameters with loss: {halving_losses[sample_indices[0]][-1]}")
    for k, v in best_parameter_sample.items():
        if k == "input_features":
            print(f"\t | {k} - {len(v)} features")
        else:
            print(f"\t | {k} - {v}")
    
    with open(hyperparams_path , 'w') as hpf:
        json.dump(best_parameter_sample, hpf)

    return best_parameter_sample
        
## Training Loops
def train_one_epoch(epoch_index, training_loader: DataLoader, optimizer, model, checkpoint_dir, p_bar=None, batch_err_log_path=None, fold_idx=None):
    def track_loss(running_loss, frequency):
        last_loss = running_loss / frequency # average loss per batch
        if fold_idx is None:
            print(f'    | batch {i+1} loss: {last_loss:.6f}')
        return last_loss
    
    fold_str = f'{fold_idx} - ' if fold_idx is not None else ''
    losses = []
    running_loss = 0.
    last_loss = 0.

    length = len(training_loader)
    print(f"    | {fold_str} Batches within epoch: {length}")
    loss_output_frequency = 100
    c_task = None if p_bar is None else p_bar.add_task(f"    | Training Epoch {epoch_index+1}", total=length)
    # print(training_loader.dataset[0][0].dtype, training_loader.dataset[0][1].dtype)
    for i, data in enumerate(training_loader):
        # Each 'data' return is a tuple of batched input features, labels, sequence lengths (if padded), and annotations
        inputs, labels, seq_lengths, annotations, dropped = data
        # print(f"input shape: {inputs.shape} - expect [Batch x Window Length x Input Channels] / [B, T, C]")
        if len(dropped) > 0:
            print(f"{fold_str}{len(dropped)} trials were dropped from the batch, check logs for cause - {dropped}")
            if batch_err_log_path is not None and isdir(dirname(batch_err_log_path)):
                with open(batch_err_log_path, 'a') as batch_err_log_file:
                    batch_err_log_file.writelines(dropped)

        # print(packed_data, inputs.shape, labels.shape)
        inputs = inputs.to("cuda:0")
        labels = labels.to("cuda:0")
        
        optimizer.zero_grad()

        # Make predictions for this batch
        if model.packed:
            predictions = model(inputs, seq_lengths)
        else:
            predictions = model(inputs)

        loss = model.calc_loss(predictions, labels, seq_lengths if model.packed else None, annotations, None)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        running_loss += loss.item()
        losses.append(loss.item())

        if i % loss_output_frequency == loss_output_frequency-1:
            last_loss = track_loss(running_loss, loss_output_frequency)
            if checkpoint_dir is not None:
                with open(join(checkpoint_dir, f'TLoss.csv'), 'a') as training_logs:
                    training_logs.write(f"E{epoch_index},{i+1},{last_loss:.6f}\n")
            running_loss = 0.
        
        if c_task is not None:
            p_bar.update(c_task, advance=1)
    if c_task is not None:
        p_bar.remove_task(c_task)

    return np.mean(losses)

def train_model(model: nn.Module, datasets, optimizer, checkpoint_dir, epoch_count = 50, last_checkpoint_path: Path|None = None, plot_dir = None, p_bar = None, epsilon = 5e-3, patience = None, report_func=(None, None), batch_err_log_dir=None, fold_idx=None):
    fold_str = f'{fold_idx} - ' if fold_idx is not None else ''
    first_epoch_num = 0
    if last_checkpoint_path is not None and checkpoint_dir is not None:
        # checkpoint_dir = dirname(last_checkpoint_path)
        first_epoch_num = int(last_checkpoint_path.stem[7:]) + 1
        validation_logs_pth = join(checkpoint_dir, "VLoss.csv")
        if isfile(validation_logs_pth):
            validation_logs = pd.read_csv(validation_logs_pth, names=["Epoch", "Validation Loss"])
            validation_logs = validation_logs.loc[:first_epoch_num, :]
            validation_logs.to_csv(validation_logs_pth, index=False, header=False)

    best_vloss = 1_000_000.
    last_vloss = []
    for epoch_number in range(first_epoch_num, epoch_count):
        print(f'  | {fold_str}EPOCH {epoch_number+1}/{epoch_count}')

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        train_batch_err_log_path = None
        validation_batch_err_log_path = None
        if batch_err_log_dir is not None:
            train_batch_err_log_path = f"{batch_err_log_dir}train_batch_err.log"
            validation_batch_err_log_path = f"{batch_err_log_dir}validation_batch_err.log"
        # reset, as we only want to report the final validation
        avg_loss = train_one_epoch(epoch_number, datasets[0], optimizer, model, checkpoint_dir, p_bar, train_batch_err_log_path, fold_idx=fold_idx)

        # Set the model to evaluation mode, disabling dropout and using population statistics for batch normalization.
        model.eval()
        running_vloss = 0.0

        # initialise the confusion matrices
        if report_func[0] is not None:
            report_func[0](None, None)

        # Disable gradient computation and reduce memory consumption.
        # TODO - Trial level accuracy
        #   We want to have an understanding of the trial-level accuracy, e.g. for a given trial, does it detect the hold-phase occurs, and how often does it incorrectly predict pointing?
        #   The reason being, practical application would only need to evaluate the pointing direction once during the gesture, while hopefully not processing pointing when it does not occur.

        if datasets[1] is not None:
            with torch.no_grad():
                v_task = None if p_bar is None else p_bar.add_task(f"    | {fold_str}Evaluating Model On Validation Data.", total=len(datasets[1]))
                for i, vdata in enumerate(datasets[1]):
                    vinputs, vlabels, vseq_lengths, vannotations, vdropped = vdata
                    if len(vdropped) > 0:
                        print(f"{fold_str}{len(vdropped)} trials were dropped from the batch, check logs for cause - {vdropped}")
                        if validation_batch_err_log_path is not None and isdir(dirname(validation_batch_err_log_path)):
                            with open(validation_batch_err_log_path, 'a') as batch_err_log_file:
                                batch_err_log_file.writelines(vdropped)

                    vinputs = vinputs.to("cuda:0")
                    vlabels = vlabels.to("cuda:0")

                    if model.packed:
                        vprediction = model(vinputs, vseq_lengths)
                    else:
                        vprediction = model(vinputs)

                    vloss = model.calc_loss(vprediction, vlabels, vseq_lengths if model.packed else None, vannotations, report_func[1])
                    running_vloss += vloss.item()
                    if v_task is not None:
                        p_bar.advance(v_task, advance=1)
                if v_task is not None:
                    p_bar.remove_task(v_task)
            
            avg_vloss = running_vloss / (i + 1)
            print(f'    | {fold_str}LOSS - training: {avg_loss:.6f}, validation: {avg_vloss:.6f}')
        
            if checkpoint_dir is not None:
                with open(join(checkpoint_dir, f'VLoss.csv'), 'a') as validation_logs:
                    validation_logs.write(f"E{epoch_number},{avg_vloss:.6f}\n")

            # Track best performance, and save the model's state
            if avg_vloss < best_vloss:
                best_vloss = avg_vloss

                if plot_dir is not None and report_func[0] is not None:
                    report_func[0](plot_dir, f"V{epoch_number}")

                if checkpoint_dir is not None:
                    old_checkpoints = sorted(
                        [d for d in listdir(checkpoint_dir) if d.endswith(".pt") or d.endswith('.pt2')], 
                        key=lambda f: int(f[7:-4 if f.endswith('.pt2') else -3])
                    )
                    if len(old_checkpoints) > 3:
                        for old_chkpt in old_checkpoints[:-3]:
                            remove(join(checkpoint_dir, old_chkpt))
                    model_path = f'model-V{epoch_number}.pt2'
                    torch.save({
                        ModelKeys.MODEL_WEIGHTS: model.state_dict(),
                        ModelKeys.OPTIMISER_STATE: optimizer.state_dict(),
                        ModelKeys.EPOCH_NUM: epoch_number
                    }, join(checkpoint_dir, model_path))
                    
            last_vloss.append(avg_vloss)
            if patience is not None and len(last_vloss) >= patience:
                min_loss_idx = np.nanargmin(last_vloss)
                # if the min loss is the first loss
                if min_loss_idx == 0:
                    min_loss = last_vloss[min_loss_idx]
                    print(f"    | {fold_str}Early Exit, None of the last {patience} runs have improved (Best loss: {min_loss:.4f}).")
                    break
                else:
                    min_loss = last_vloss[min_loss_idx]
                    oldest_loss = last_vloss[0]
                    loss_diff = oldest_loss - min_loss
                    # Check if the loss difference is below epsilon
                    if loss_diff < epsilon:
                        print(f"    | {fold_str}Early Exit, None of the last {patience} runs have improved on the oldest loss by more than {epsilon} (Oldest Loss: {oldest_loss:.4f}, Best loss: {min_loss:.4f}, Diff: {loss_diff}).")
                        break
                    
                # trim loss buffer to patience length - 1
                last_vloss = last_vloss[1:patience+1]
        else:
            print(f'    | {fold_str}LOSS - training: {avg_loss:.6f}')

    return best_vloss, checkpoint_dir
