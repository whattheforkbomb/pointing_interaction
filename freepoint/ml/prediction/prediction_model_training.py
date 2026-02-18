import sys
from os.path import isfile, realpath, dirname
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

## Util
import traceback
import sys
import argparse
import datetime
from rich.progress import Progress
from datetime import datetime
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, root_mean_squared_log_error
import json
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import math
import scipy.stats
# from torchsummary import summary

## Data
from os.path import isfile, isdir, join, dirname, basename
from os import getpid, mkdir, listdir, rmdir, remove
from pathlib import Path
from collections import OrderedDict
import numpy as np
import pandas as pd
from itertools import product
from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
import ml.common.core_model_training as core

## Torch ML
### Model
import torch
from torch import LongTensor, FloatTensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.autograd import Variable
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

# TODO:
# - Setup training loop. Should already be in 'core', but double check and simplify.
#   - Train one epoch
#     - set model to train
#     - feed training data batches
#     - calculate loss for each batch
#     - run backprop after each batch
#   - validate after training set, using v_loss for early termination and model selection
#   - once trained, evaluate over testing set to determine model accuracy and performance.
# - Update models to provide hyperparameter grid, nan_strategy, padding bool (whether they need to be packed and padded for batching), and builder (from hyperparam grid)

### Util - Should be able to extract to core model tuning script
def save_logs(log, level, msg):
    if log is not None:
        with open(log[0], 'a') as gap_fill_logs:
            gap_fill_logs.write(f"{level}\t{log[1]}\t{msg}\n")

def plot_halving_loss(iterations, cvloss, output_dir):
    labels = []
    losses = []
    for k in cvloss.keys():
        loss = cvloss[k]
        omitted_iterations = len(loss[k]) - iterations+1
        if omitted_iterations > 0:
            loss.extend([np.nan for _ in range(omitted_iterations)])
        labels.append(k)
        losses.append(loss)

    fig, ax = plt.subplots(figsize=(16,9))        # tloss = tloss.groupby("Epoch")
    
    
    ax.plot(labels, losses)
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

### Models
## Can change to bayesian using:
# 1:  Bayesian-torch (bayesian by backpropogation), just call function from lib to convert model to use distributions for weights and outputs
# 2:  Have model predict mean and variance for Gaussians representing the ray pitch and yaw, then use a loss function which samples from the prediction to see if the actual ray is likely.
# Only downsides are that these will only produce unimodal distributions, but should help to cover spread due to pose uncertainty.
class LSTMPointingPrediction(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "hidden_size", "lstm_layers", "fcn_layers", "fcn_width", "output_channels", "output_distribution"])

    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate):    
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]), 
            # "hidden_size": sorted(prng.choice(np.arange(8, 64, dtype=int), size=8, replace=False).tolist(), reverse=True),
            ("hidden_size", lambda hp: stats.randint(8, 64).rvs()),
            ("lstm_layers", lambda hp: stats.randint(2, 16).rvs()),
            ("fcn_layers", lambda hp: stats.randint(2, 8).rvs()),
            ("fcn_width", lambda hp: stats.randint(8, 128).rvs()),
        ]

    @property
    def packed(self):
        return True
    
    @property
    def built(self):
        return self._built
    
    def loss_func(self, labels, predictions):
        return negative_log_likelihood_loss(labels, predictions) if self._output_distribution else torch.nn.MSELoss()(labels, predictions)
    
    def from_hyperparams(self, **hyperparams):
        self._built = False
        invalid_params = []
        for k, v in hyperparams.items():
            if k in LSTMPointingPrediction._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_distribution":
                        self.__dict__[f"_{k}"] = v
                        self.__dict__[f"_output_channels"] = 4 if v else 2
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

        if self._fcn_layers < 2:
            self.fc = nn.Linear(self._fcn_width, self._output_channels, device=self.device)
        else:
            seq = [nn.Linear(self._hidden_size, self._fcn_width, device=self.device)]
            if self._fcn_layers > 2:
                seq.extend([nn.Linear(self._fcn_width, self._fcn_width, device=self.device) for _ in range(self._fcn_layers-2)])
            self.fc = nn.Sequential(*seq, nn.Linear(self._fcn_width, self._output_channels, device=self.device))

        self._built = True

    def __init__(self, output_distribution, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self._built = False
        self.window_size = None
        self.name = "LSTM"
        self.output_window_size = -1
        self.device = device
        self.dropout = dropout
        self.from_hyperparams(**{"output_distribution": output_distribution} | kwargs)

    def nan_strategy(self, input_features, output_features, gap_fill_log_file, expected_trial_length,):
        return lambda df, trial_key, phase_frame_indices: drop_nan(df, input_features, output_features, log=(gap_fill_log_file, trial_key), phase_frame_indices=phase_frame_indices)
        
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
            packed_in = pack_padded_sequence(x, seq_lengths.cpu(), batch_first=True, enforce_sorted=False)
        else:
            packed_in = x

        packed_out, (h_out, c_out) = self.lstm(packed_in)#, (h_0, c_0))
        
        if seq_lengths is not None:
            padded_out, input_sizes = pad_packed_sequence(packed_out, batch_first=True)
        else:
            padded_out = packed_out
        # h_out = h_out.view(-1, self.hidden_size)
        out = self.fc(padded_out)

        if self._output_distribution:
            # mean for yaw and pitch
            mean = out[...,0:2][..., None]
            
            # std.dev. for yaw and pitch
            std = out[..., 2:4][..., None]
            # ensure we always obtain a positive value for the std
            std = torch.clamp(std, min=0.01)
            
            out = torch.distributions.Normal(mean, std)

        return out

# derived from https://www.kaggle.com/code/ceshine/pytorch-temporal-convolutional-networks
class TCNBlockLayer(nn.Module):
    '''
    in_channels: number of features input to the layer.
    out_channels: number channels to feed into next layer.
    kernel_size: size of convolution kernel ()
    '''
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout = 0.3, device='cpu'):
        super().__init__()
        self.pad = torch.nn.ZeroPad1d((padding, 0))
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, 0, dilation, device=device)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride, 0, dilation, device=device)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.net = nn.Sequential(self.pad, self.conv1, self.relu, self.dropout, self.pad, self.conv2, self.relu, self.dropout)
        # self.downsample = nn.Conv1d(in_channels, out_channels, 1, device=device) if in_channels != out_channels else None
        print(f"L1: ({in_channels}, {out_channels}), L2: ({out_channels}, {out_channels})")

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        # if self.downsample is not None:
        #     self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        # print(f"Block TCN Tensor shape: {x.shape}")
        out = (self.net(x).unsqueeze(2)).squeeze(2)
        # out = self.net(x)
        # res = x if self.downsample is None else self.downsample(x)
        return self.relu(out)

class TCNPointingPrediction(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "window_size", "predicted_frames", "channel_base", "kernel_size", "depth", "dilation_base", "dilation_base", "output_distribution", "residual_blocks", "one_by_one_conv"])
    
    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate):
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]), 
            ("window_size", lambda hp: stats.randint(10//sample_rate, np.min([75//sample_rate, expected_trial_length//sample_rate])).rvs()), # pick between 0.5 - 3s for window size
            ("predicted_frames", lambda hp: 1 if hp["window_size"] < 3 else stats.randint(1, int(hp["window_size"] * 0.75)).rvs()), # this is dependent on the window size...
            ("depth", lambda hp: stats.randint(2, 5).rvs()),
            ("channel_base", lambda hp: 2**(stats.randint(6,9).rvs())),
            ("kernel_size", lambda hp: stats.randint(6, 24).rvs()),
            ("dilation_base", lambda hp: stats.randint(2, 4).rvs()),
            ("residual_blocks", lambda hp: False),
            ("one_by_one_conv", lambda hp: False)
        ]
    
    def nan_strategy(self, input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key), phase_frame_indices=phase_frame_indices)

    @property
    def packed(self):
        return False
    
    @property
    def built(self):
        return self._built
    
    def loss_func(self, labels, predictions):
        return negative_log_likelihood_loss(labels, predictions) if self._output_distribution else torch.nn.MSELoss()(labels, predictions)
    
    def from_hyperparams(self, **hyperparams):    
        self._built = False
        invalid_params = []
        for k, v in hyperparams.items():
            if k in TCNPointingPrediction._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_distribution":
                        self.__dict__[f"_{k}"] = v
                        self.__dict__[f"_output_channels"] = 4 if v else 2
                    case _:
                        self.__dict__[f"_{k}"] = v
            else:
                invalid_params.append(k)
        if len(invalid_params) > 0:
            print(f"Invalid parameters were given and ignored: {', '.join(invalid_params)}")

    def build_network(self, hyperparams = None):
        if hyperparams is not None:
            self.from_hyperparams(**hyperparams)
            
        layers = []
        mid_layer = (self._depth-1) / 2
        layer_in = self._input_size
        for i in range(self._depth):
            dilation_size = self._dilation_base ** i
            padding = (self._kernel_size-1) * dilation_size
            layer_out = self._channel_base // int(np.abs(mid_layer - i)+1)# if i < depth else window_size
            print(f"Block-{i}, in_channels: {layer_in}, channel_base: {layer_out}, dilation: {dilation_size}, kernel: {self._kernel_size}, padding: {padding}")
            layers.append(TCNBlockLayer(layer_in, layer_out, self._kernel_size, stride=1, dilation=dilation_size,
                                     padding=padding, dropout=self.dropout, device=self.device))
            layer_in = layer_out
        # layers.append(nn.Conv1d(layer_out, layer_out, 1, device=device))
        print(f"Decoder, window_size = {self._window_size}, last_layer_channels: {layer_out}, last_layer_size: {layer_out*self._window_size}, output: ({self._predicted_frames}, {self._output_channels})")
        self.decoder = nn.Sequential(nn.Flatten(), nn.Linear(layer_out*self._window_size, layer_out, device=self.device), nn.Linear(layer_out, self._output_channels*self._predicted_frames, device=self.device), nn.Unflatten(1, (self._predicted_frames, self._output_channels)))
        self.network = nn.Sequential(*layers)
        self._built = True


    def __init__(self, output_distribution, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self._built = False
        self.name = "TCN"
        self.device = device
        self.dropout = dropout
        self.from_hyperparams(**{"output_distribution": output_distribution} | kwargs)
        

    def forward(self, x, features_first=False):
        assert self._built

        # print(f"Model Input Tensor shape: {x.shape}")
        if not features_first:
            x = x.transpose(1,2)
        
        res = self.network(x)
        # print(f"Blocks Output Tensor shape: {res.shape}")
        
        res = self.decoder(res)

        # print(f"Model Output Tensor shape: {res.shape}")
        return res

### Training - Should be able to extract to core model tuning script

## Training Util
def negative_log_likelihood_loss(dists, labels):
    mean = dists[..., :2] #[..., None]
    
    # std.dev. for yaw and pitch
    std = dists[..., 2:] #[..., None]
    # ensure we always obtain a positive value for the std
    std = torch.clamp(std, min=0.01)
    
    normals = torch.distributions.Independent(torch.distributions.Normal(mean, std), 1)
    return -normals.log_prob(labels).mean()

def test_model(model, test_dataset, padding, loss_function):
    model.eval()
                
    hipfire_eval = {
        "LOSS": [],
    }
    proximal_eval = {
        "PREDICTION": [],
        "ACTUAL": []
    }
    outstretched_eval = {
        "PREDICTION": [],
        "ACTUAL": []
    }
    cm = {
        "PREDICTION": [],
        "ACTUAL": []
    }
    
    # Can probably extract this
    with torch.no_grad(), Progress() as p_bar:
        t_task = p_bar.add_task(f"  | Evaluating Model on Testing Data.", total=len(test_dataset))

        for i, tdata in enumerate(test_dataset):
            tinputs, tlabels, tseq_lengths, annotations = tdata
            tinputs = tinputs.to("cuda:0")
            tlabels = tlabels.to("cuda:0")

            if padding:
                toutputs = model(tinputs, tseq_lengths)
                toutputs = toutputs.view(-1, toutputs.size(-1))  # Flatten outputs for loss calculation
                tlabels = tlabels[:, :toutputs.size(0), :].view(-1)
                toutputs_list = toutputs.to("cpu").numpy().tolist()
                tlabels_list = tlabels.to("cpu").numpy().tolist()
            else:
                toutputs = model(tinputs)
                toutputs = toutputs.view(-1, toutputs.size(-1))
                tlabels = tlabels.view(-1)
                toutputs_list = toutputs.to("cpu").numpy().tolist()
                tlabels_list = tlabels.view(-1).to("cpu").numpy().tolist()
            match annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1][0]:
                case "OUTSTRETCHED":
                    outstretched_eval["ACTUAL"].extend(tlabels_list)
                    outstretched_eval["PREDICTION"].extend(toutputs_list)
                case "PROXIMAL":
                    proximal_eval["ACTUAL"].extend(tlabels_list)
                    proximal_eval["PREDICTION"].extend(toutputs_list)
                case "HIP-FIRE":
                    hipfire_eval["ACTUAL"].extend(tlabels_list)
                    hipfire_eval["PREDICTION"].extend(toutputs_list)
            cm["ACTUAL"].extend(tlabels_list)
            cm["PREDICTION"].extend(toutputs_list)
            with open(join(model_tuning_dir, f'CVLoss.csv'), 'a') as validation_logs:
                cv_loss = loss_function(tlabels_list, toutputs_list)
                validation_logs.write(f"{grid_name},E{i},{cv_loss:.6f}\n")
            p_bar.advance(t_task)
        plot_stats({"Outstretched": outstretched_eval, "Proximal": proximal_eval, "HipFire": hipfire_eval, "Overall": cm}, None, None, model_tuning_dir)

## Parameter Tuning
def halving_random_parameter_search(
    model, training_data_dirs, input_feature_lists, output_features, expected_trial_length,
    sample_rate, checkpoint_dir, cache_limit, classification,
    trials=None, batch_size=128, halving_rounds = 5, max_dataset_ratio=0.4, max_epoch_count=10, halving_factor=1.5, epsilon=5e-3
):
    model_tuning_dir = join(checkpoint_dir, "Tuning")
    if not isdir(model_tuning_dir):
        mkdir(model_tuning_dir)
    feature_processing_log_file = join(model_tuning_dir, "trial_extraction_logs.tsv")
    gap_filling_log_file = join(model_tuning_dir, "gap_filling_logs.tsv")
    dataset_parameter_keys = set(["input_features", "window_size", "predicted_frames"])
    
    def calculate_budget(sample_count):
        final_training_budget = max_dataset_ratio
        budget = [(final_training_budget, max_epoch_count)]
        rounds = math.floor(math.log2(sample_count))+1
        for _ in range(2, rounds):
            budget.append((budget[-1][0] / halving_factor, max_epoch_count))

        budget.reverse()

        return budget

    # TODO: potentially adjust budget to produce dataset size and epoch count pairs, rather than just halving the dataset size
    #   We can then limit to only 25% of data, but just increase epoch count after certain point, ensuring a minimum 5% dataset count.
    def sample_hyperparameters(halving_rounds):
        # sort functions for ordering the samples to reduce dataset reloading
        def input_feature_sort(sample): # for lstms (don't use windows)
            return len(sample["input_features"])
        def input_output_feature_sort(sample): # for tcns (require window input and output)
            return (input_feature_sort(sample), sample["window_size"], sample["predicted_frames"])

        parameter_grid = model.get_hyperparameter_grid(input_feature_lists, expected_trial_length, sample_rate)
        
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

        # sample (params, loss), budget
        return sorted(list(samples), key=input_output_feature_sort if "predicted_frames" in samples[0] else input_feature_sort, reverse=True), budget
    
    # for a given grid of samples, run leave n out cross validation for each sample
    def search_halving_grid(grid, sample_indices, halving_iteration, dataset_limit, epoch_count):
        previous_hp = {}
        dataset = None
        grid_name = f"{halving_iteration}-halving"
        halving_logs_path = join(checkpoint_dir, f"{grid_name}.log")
        last_grid_idx = 0
        best_loss = 1_00_000
        hpg_logs = []

        if isfile(halving_logs_path):
            hpg_logs = pd.read_csv(halving_logs_path, names=["parameter_idx", "vloss"])
            best_loss = np.nanmin(hpg_logs["vloss"].values)
            last_grid_idx = hpg_logs.shape[0]
            hpg_logs = hpg_logs.values.tolist()
            print(f"    | {grid_name} processing previously attempted ({last_grid_idx} iteration/s)")

        for hpg_idx in sample_indices[last_grid_idx:]:
            hp = grid[hpg_idx]
            hp_string = '\n      | '.join([f'{k} - {v if k != "input_features" else len(v)}' for k, v in hp.items()])
            print(f"    | HyperParams-{hpg_idx}\n      | {hp_string}")
            nan_strategy = model.nan_strategy(hp["input_features"], output_features, gap_filling_log_file, expected_trial_length)
            loss_function = model.loss_func

            # Avoid reloading the cached data if the dataset i/o hasn't changed.
            different_params = [k for k in dataset_parameter_keys if k not in previous_hp or hp[k] != previous_hp[k]]
            if len(different_params) > 0:
                data_cache = OrderedDict()
                dataset = PointingDatasetBuilder(
                    training_data_dirs, 
                    data_cache,
                    nan_strategy,
                    lambda df, trial_key: get_features(df, hp["input_features"], output_features, hp.get("window_size", None), hp.get("predicted_frames", -1), log=(feature_processing_log_file, trial_key)), 
                    hp.get("predicted_frames", -1), 
                    hp.get("window_size", -1),
                    cache_limit,
                    frame_restrictions=PointingDatasetBuilder.PREDICT_HOLD if hp.get("predicted_frames", -1) > 0 else PointingDatasetBuilder.HOLD_ONLY,
                    sample_rate=sample_rate,
                    trials=trials
                )
                print(f"    | Building Dataset with new parameters.")
                
                with Progress() as p_bar:
                    dataset = dataset.build(progress_bar=p_bar)
            else:
                print(f"    | Reusing dataset as no relevant parameters adjusted.")
            previous_hp = {**hp}

            print(f"    | Splitting Dataset for Leave N Out Cross Validation.")
            cv_folds = dataset.cv_split_dataset(
                3, 
                [lambda a: a[PointingDatasetBuilder.CLUSTER]], 
                (dataset_limit, [lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1], lambda a: a[PointingDatasetBuilder.DATASET_ID]])
            )

            cv_losses = []
            for i, (train_indices, validate_indices, fields) in enumerate(cv_folds):
                print(f"    |\n    | Leave N Out Fold {i+1} / {len(cv_folds)} (T:{train_indices.shape[0]}, V:{validate_indices.shape[0]})\n      | {fields}")
                # update the model to use the new parameters
                model.from_hyperparams(**hp)
                model.build_network()
                optimiser = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
                train_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices), collate_fn=PointingDataset.collate)
                validate_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(validate_indices), collate_fn=PointingDataset.collate)
                
                # print(train_dataset.dataset[0])
                v_loss, _ = train_model(model, (train_dataset, validate_dataset), loss_function, optimiser, None, epoch_count, epsilon = epsilon, patience=3, classification=classification)
                cv_losses.append(v_loss)
            avg_cv_loss = np.nanmean(cv_losses)
            hpg_logs.append([hpg_idx, avg_cv_loss])
            with open(halving_logs_path, 'a') as hpg_log_file:
                hpg_log_file.write(f"{hpg_idx},{avg_cv_loss}\n")

            if avg_cv_loss < best_loss:
                print(f"    | New Optimal {grid_name} Identified (Last Best: {best_loss:.4f} Vs New Best: {avg_cv_loss:.4f})")
                                
                feature_file  = join(checkpoint_dir, f"{grid_name}.json")
                with open(feature_file , 'w') as hpf:
                    json.dump(hyperparams, hpf)
        
        return hpg_logs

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
        if hyperparams is not None:
            print(f"Skipping as hyperparameters already tuned - {hyperparams_path}")
            model.from_hyperparameters(hyperparams)
            model.build_network()
            return hyperparams, model
        
    samples = None
    if isfile(hpg_path):
        with open(hpg_path, 'r') as hpg_file:
            print(f"Loading previous parameter samples from: {hpg_path}")
            samples = json.load(hpg_file)
            budget = calculate_budget(len(samples))
    
    if samples is None:
        print(f"No previous samples found/loaded, generating parameter samples for {halving_rounds} halving rounds.")
        samples, budget = sample_hyperparameters(halving_rounds)
        with open(hpg_path, 'w') as hpg_file:
            json.dump(samples, hpg_file, cls=core.json_serialize)
    
    print(f"Computed budget: {', '.join([f'{i+1}-{b}' for i, b in enumerate(budget)])}")
    
    sample_indices = [i for i in range(len(samples))]
    halving_losses = {k: [] for k in sample_indices}
    for idx, (dataset_size, epoch_count) in enumerate(budget):
        if len(sample_indices) < 2:
            print(f"Somehow ended-up with only one sample, skipping halving iteration {idx}")
            break
        cv_losses = search_halving_grid(samples, sample_indices, idx, dataset_size, epoch_count)
        for k, cv in cv_losses:
            halving_losses[k].append(cv)

        cv_losses = sorted(cv_losses, key=lambda x: x[1])
        top_half = cv_losses[:len(cv_losses) // 2]
        print(f"Next half: {top_half}")
        sample_indices = [l[0] for l in top_half]

    plot_halving_loss(len(budget), halving_losses, model_tuning_dir)
    
    best_parameter_sample = samples[sample_indices[0]]
    print(f"Halving Random Grid Search parameter tuning found the below parameters with loss: {halving_losses[sample_indices[0]][-1]}")
    for k, v in best_parameter_sample.items():
        if k == "input_features":
            print(f"\t | {k} - {len(v)} features")
        else:
            print(f"\t | {k} - {v}")
    
    return best_parameter_sample
        
## Training Loops
def train_one_epoch(epoch_index, loss_fn, training_loader: DataLoader, optimizer, model, checkpoint_dir):
    def track_loss(running_loss, frequency):
        last_loss = running_loss / frequency # average loss per batch
        print(f'    | batch {i+1} loss: {last_loss:.6f}')
        return last_loss

    losses = []
    running_loss = 0.
    last_loss = 0.

    length = len(training_loader)
    print(f"    | Batches within epoch: {length}")
    loss_output_frequency = 100
    with Progress() as p_bar:
        c_task = p_bar.add_task(f"    | Training Epoch {epoch_index}", total=length)
        # print(training_loader.dataset[0][0].dtype, training_loader.dataset[0][1].dtype)
        for i, data in enumerate(training_loader):
            # Each 'data' return is a tuple of batched input features, labels, sequence lengths (if padded), and annotations
            inputs, labels, seq_lengths, _ = data
            # print(packed_data, inputs.shape, labels.shape)
            inputs = inputs.to("cuda:0")
            labels = labels.to("cuda:0")
            
            optimizer.zero_grad()

            # Make predictions for this batch
            if model.packed:
                outputs = model(inputs, seq_lengths)
            else:
                outputs = model(inputs)

            # unpack output if required (derived from copilot generated code)
            if model.packed:
                # Mask to identify valid (non-padded) values
                mask = torch.arange(outputs.size(1)).expand(len(seq_lengths), outputs.size(1)) < seq_lengths.unsqueeze(1)
                mask = mask.unsqueeze(-1).expand_as(outputs)

                # Compute the loss only for valid values
                outputs = outputs[mask].view(-1, outputs.size(-1))  # Flatten outputs for loss calculation
                labels = labels[mask[:, :, 0]].view(-1)
            else:
                # print(outputs.shape, labels.shape)
                outputs = outputs.view(-1, outputs.size(-1))
                labels = labels.view(-1, labels.size(-1))

            # Compute the loss and its gradients
            # print(f"Calculating loss, output shape: {outputs.shape}, labels shape: {labels.shape}")
            # print(outputs.shape, labels.shape)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            losses.append(loss.item())

            if i % loss_output_frequency == loss_output_frequency-1:
                last_loss = track_loss(running_loss, loss_output_frequency)
                if checkpoint_dir is not None:
                    with open(join(checkpoint_dir, f'TLoss.csv'), 'a') as training_logs:
                        training_logs.write(f"E{epoch_index},{i+1},{last_loss:.6f}\n")
                running_loss = 0.
            
            p_bar.update(c_task, advance=1)

    return np.mean(losses)

def train_model(model: nn.Module, datasets, loss_fn, optimizer, checkpoint_dir, epoch_count = 50, last_checkpoint_path = None, plot_dir = None, epsilon = None, patience = 20, classification=True):
    first_epoch_num = 0
    if last_checkpoint_path is not None:
        checkpoint_dir = dirname(last_checkpoint_path)
        first_epoch_num = int(basename(last_checkpoint_path)[7:-3]) + 1

    best_vloss = 1_000_000.
    last_vloss = []
    for epoch_number in range(first_epoch_num, epoch_count):
        print(f'  | EPOCH {epoch_number+1}/{epoch_count}')

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_number, loss_fn, datasets[0], optimizer, model, checkpoint_dir)

        # Set the model to evaluation mode, disabling dropout and using population statistics for batch normalization.
        model.eval()
        running_vloss = 0.0

        # TODO: Possibly create a means to have a confusion matrix based on the nearest target? Otherwise just rely on MSE (or whichever error we choose)
        # cm = {
        #     "ACTUAL": [],
        #     "PREDICTION": []
        # }
        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad(), Progress() as p_bar:
            v_task = p_bar.add_task(f"    | Evaluating Model On Validation Data.", total=len(datasets[1]))
            for i, vdata in enumerate(datasets[1]):
                vinputs, vlabels, vseq_lengths, _ = vdata
                vinputs = vinputs.to("cuda:0")
                vlabels = vlabels.to("cuda:0")
                if model.packed:
                    voutputs = model(vinputs, vseq_lengths)
                else:
                    voutputs = model(vinputs)

                # print(vlabels.shape, voutputs.shape, classification, model.packed)
                # excluding padded data from loss calcs (derived from copilot generated code)
                if model.packed:
                    voutputs = voutputs.view(-1, voutputs.size(-1))
                    vlabels = vlabels[:, :voutputs.size(0), :].view(-1)
                    if classification:
                        voutputs = torch.argmax(voutputs.to("cpu"), dim=1)
                else:
                    vlabels = vlabels.view(-1, vlabels.size(-1))
                    voutputs = voutputs.view(-1, voutputs.size(-1))
                    if classification:
                        voutputs = torch.argmax(voutputs.to("cpu"), dim=-1)
                

                # print(vlabels.shape, voutputs.shape)
                voutputs_list = voutputs.to("cpu").numpy().tolist()
                vlabels_list = vlabels.to("cpu").numpy().tolist()
                vloss = loss_fn(voutputs, vlabels)
                running_vloss += vloss.item()
                p_bar.advance(v_task, advance=1)
                
                # cm["ACTUAL"].extend(vlabels_list)
                # cm["PREDICTION"].extend(voutputs_list)
        
        avg_vloss = running_vloss / (i + 1)
        print(f'    | LOSS - training: {avg_loss:.6f}, validation: {avg_vloss:.6f}')
        
        if checkpoint_dir is not None:
            with open(join(checkpoint_dir, f'VLoss.csv'), 'a') as validation_logs:
                validation_logs.write(f"E{epoch_number},{avg_vloss:.6f}\n")

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            if plot_dir is not None:
                # plot_stats(None, None, None, plot_dir, epoch_number)
                with open(join(plot_dir, f'VRMSLE.csv'), 'a') as validation_logs:
                    rmsle = root_mean_squared_log_error(vlabels_list, voutputs_list)
                    validation_logs.write(f"E{epoch_number},{rmsle:.6f}\n")

            if checkpoint_dir is not None:
                old_checkpoints = sorted([d for d in listdir(checkpoint_dir) if d.endswith(".pt")], key=lambda f: int(f[7:-3]))
                if len(old_checkpoints) > 3:
                    for old_chkpt in old_checkpoints[:-3]:
                        remove(join(checkpoint_dir, old_chkpt))
                model_path = f'model-V{epoch_number}.pt'
                torch.save(model.state_dict(), join(checkpoint_dir, model_path))
                    
        last_vloss.append(avg_vloss)
        if len(last_vloss) > patience:
            last_vloss = last_vloss[1:patience+1]
            min_loss = np.nanargmin(last_vloss)
            if min_loss > 0:
                max_loss = np.max(last_vloss[:min_loss])
            else:
                max_loss = last_vloss[min_loss]
            min_loss = last_vloss[min_loss]
            loss_diff = max_loss - min_loss
            if loss_diff < epsilon:
                print(f"    | Early Exit, None of the last 5 runs have improved on the best loss by more than {epsilon} (Max: {max_loss:.4f}, Min: {min_loss:.4f}, Diff: {loss_diff}).")
                break

    return best_vloss, checkpoint_dir


### Dataset Util - Should be able to extract to core model tuning script
def pad(df, expected_sequence_length, tailing=True, dtype=np.float32):
        if expected_sequence_length < df.shape[0]:
            print(f"Somehow ended-up with a dataframe rows ({df.shape[0]}) exceeding the expected length ({expected_sequence_length})")
        missing_rows = expected_sequence_length - df.shape[0]
        missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=dtype)
        missing_rows = pd.DataFrame(missing_rows, columns=df.columns)
        df = pd.concat([df, missing_rows] if tailing else [missing_rows, df], axis=0)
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
    if phase_frame_indices is not None:
        for k in phase_frame_indices.key():
            phase_frame_indices[k] = phase_frame_indices[k] - np.sum(nan_index[:phase_frame_indices[k]])
    
    # remove nan values
    return df.loc[~nan_index], phase_frame_indices

def fill_nan(df, in_features, out_features, expected_sequence_length, log, phase_frame_indices):
    features_in_dataset = [f for f in in_features if f in df]
    missing_features = list(set(in_features) - set(features_in_dataset))
    if len(missing_features) > 0:
        # input_frame = pad(input_frame, 1, missing_features)
        # print(f"Trial is missing features {log[1]}")
        save_logs(log, "ERROR", f"Features are missing: {missing_features}")
        return None, phase_frame_indices
    
    if df.shape[0] < expected_sequence_length:
        missing_rows = expected_sequence_length - df.shape[0]
        missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=np.float64)
        missing_rows = pd.DataFrame(missing_rows, columns=df.columns)
        df = pd.concat([df, missing_rows], axis=0)

    nan_index = df[features_in_dataset].isnull()
    nan_frames = []
    nan_cols = []
    if np.any(nan_index):
        nan_frames = df.index[np.any(nan_index, axis=1)]
        nan_cols = df[features_in_dataset].columns[nan_index.any()].tolist()
        df.loc[:, features_in_dataset] = df[features_in_dataset].ffill(axis=0, inplace=False).values
        save_logs(log, "WARNING", f"Fill Forward Performed - Filled Frames: {nan_frames}, Filled Columns: {nan_cols}")

    # if np.any(filtered_dataframe[features_in_dataset].isnull().values):
    #     filtered_dataframe.loc[:, features_in_dataset] = filtered_dataframe[features_in_dataset].bfill(axis=0, inplace=False)
    if np.any(df[features_in_dataset].isnull().values):
        print(f"Unable to fill missing data {log[1]}")
        # filtered_dataframe.loc[:, features_in_dataset] = filtered_dataframe[features_in_dataset].fillna(0., inplace=False)
        save_logs(log, "ERROR", "Unable to fill data as too much is missing")
        return None, phase_frame_indices
    # If we are batching we want data to be padded to the same length, e.g. all sequences in the batch must have the same length
    
    return df, phase_frame_indices

# How to extract features and labels from the data
def get_features(dataframe, in_features, out_features, expected_sequence_length, predicted_frames = -1, log=None):
    shape_logs = []
    # filtered_dataframe = dataframe
    shape_logs.append(f"Original dataframe shape {dataframe.shape}")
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
    shape_logs.append(f"output frame shape {output_frame.shape}")

    input_frame = filtered_dataframe.loc[:, in_features].astype('float32')
    
    # We want to pad the leading frames since we want to predict the last n valid frames
    if expected_sequence_length is not None and sequence_length < expected_sequence_length:
        input_frame = pad(input_frame, expected_sequence_length, tailing=False)
        output_frame = pad(output_frame, expected_sequence_length, tailing=False)
        save_logs(log, "WARNING", f"Window padded as frame count ({sequence_length}) doesn't match expected sequence length ({expected_sequence_length})")

    # trim output size to predicted frames, if set
    if predicted_frames > 0:
        output_frame = output_frame.iloc[-predicted_frames:, :]
        if output_frame.shape[0] > predicted_frames:
            save_logs(log, "ERROR", f"Somehow ended-up with an output frame with more rows ({output_frame.shape}) than expected predicted frame count ({predicted_frames}))")

    float64_cols = list(input_frame.select_dtypes(include='float32'))
    if len(float64_cols) > 0:
        input_frame[float64_cols] = input_frame.loc[:, float64_cols].astype('float32')

    shape_logs.append(f"input frame shape post float64 => float32 conversion {input_frame.shape}")
    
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
    
    # float64_cols = list(input_frame.select_dtypes(include='float64'))
    # if len(float64_cols) > 0:
    #     save_logs(log, "WARNING", f"Features with `Double' dtype are present even after converting to `Float'... {float64_cols}")

    return (input_frame.loc[:, in_features].astype('float32').values, output_frame.astype('float32').values, sequence_length)

### Program Setup and Start
def main(checkpoint_dir, sample_rate, architecture, expected_trial_length, input_feature_lists, output_features, skip_training, checkpoint_path, args):
    print(f"{basename(checkpoint_dir)} (PID: {getpid()}) - {torch.cuda.is_available()}")
    
    # scipy.stats.rand

    trial_extraction_log_file = join(checkpoint_dir if checkpoint_path is None else dirname(checkpoint_path), "trial_extraction_logs.tsv")
    gap_fill_log_file = join(checkpoint_dir if checkpoint_path is None else dirname(checkpoint_path), "gap_fill_logs.tsv")

    # TODO: We want to ignore any left handed pointing trials (since all data is mirrored, all trials have a right handed copy), then we can just train on the pointing hand, torso, and head features, reducing model input and hopefully complexity. Otherwise it needs to estimate direction with both hands.
    trials = PointingDatasetBuilder.__fetchtrials__(args.training_data_dir, limit=500, exclude = lambda _, trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT")
    
    model = None
    output_distribution = args.distribution
    match architecture:
        case "LSTM":
            model = LSTMPointingPrediction(output_distribution)
        case "TCN":
            model = TCNPointingPrediction(output_distribution)
    
    # Perform parameter tuning, or load last hyper_params.
    hyperparams = halving_random_parameter_search(model, args.training_data_dir, input_feature_lists, output_features, expected_trial_length, sample_rate, checkpoint_dir, args.cache_limit, False, trials, args.batch_size, args.halving_rounds, args.halving_ratio, args.halving_epochs, args.halving_factor)
    
    input_features = hyperparams.get("input_features", input_feature_lists[0])
    print(f"  | Using {len(input_features)} input features")

    if not model.built:
        model.from_hyperparams(**hyperparams)
        model.build_network()
    padding = model.packed
    nan_strategy = model.nan_strategy(input_features, output_features, gap_fill_log_file, expected_trial_length)
    
    # dataset construction (dataframes are loaded lazily (only when needed) and cached (can limit number loaded, exchanging mem usage for CPU))
    sample_rate = sample_rate if sample_rate else 1
    data_cache = OrderedDict()
    dataset_builder = PointingDatasetBuilder(
        args.training_data_dir,
        data_cache,
        nan_strategy,
        lambda df, trial_key: get_features(df, input_features, output_features, model.window_size, hyperparams.get("predicted_frames", -1), log=(trial_extraction_log_file, trial_key)), 
        hyperparams.get("predicted_frames", -1), 
        hyperparams.get("window_size", -1), 
        args.cache_limit,
        frame_restrictions=PointingDatasetBuilder.PREDICT_HOLD if hyperparams.get("predicted_frames", -1) > 0 else PointingDatasetBuilder.HOLD_ONLY,
        sample_rate=sample_rate,
        trials=trials
    )
    with Progress() as p_bar:
        dataset = dataset_builder.build(progress_bar=p_bar)

    # nan_frame_count = 0
    # frame_count = 0
    # padded_trials = 0
    # nan_feature_counts = {}
    # with Progress() as p_bar:
    #     c_task = p_bar.add_task(f"Checking Dataset data dropout", total=len(dataset))
    #     for i in range(len(dataset)):
    #         td, tlabels, seq_length, annotations = dataset[i]
    #         features = input_features
    #         nan_cells = np.isnan(td)
    #         nan_frames = np.any(nan_cells, axis = 0)
    #         if seq_length != td.shape[0]:
    #             print(f"Trial sequence length shorter than expected length, padded with {td.shape[0] - seq_length} frames.")
    #             padded_trials += 1
    #         if np.any(nan_frames):
    #             nan_frame_count += np.sum(nan_frames)
    #             frame_count += td.shape[0]
    #             for fidx, feature in enumerate(features):
    #                 if np.any(nan_cells[:, fidx]):
    #                     nf = nan_feature_counts.get(feature, (0,0))
    #                     new_tot = nf[1] + td.shape[0]
    #                     avg = ((nf[0]*nf[1]) + np.sum(nan_cells[:, fidx])) / new_tot
    #                     nan_feature_counts[feature] = (avg, new_tot)
    #         p_bar.update(c_task, advance=1)
    
    # if frame_count == 0:
    #     frame_count = 1
    # print(f"Missing Data Analysis | Padded Trials: {padded_trials} ({padded_trials/len(dataset):.5f}%), NaN Frame Percentage: {nan_frame_count / frame_count:.5f}%, NaN Frame Percentage by Feature:\n{',\n'.join([f'{a}{b[0]:.4f}' for a, b in nan_feature_counts.items()])}")
    # exit()

    # we want to ensure that data is stratified such that we have the same ratio of trials from each provided dataset within the subsets and the same ratio of behaviours.
    train_indices, validation_indices, test_indices = dataset.tvt_split_dataset(0.8, 0.8, [
        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1],
        lambda a: a[PointingDatasetBuilder.DATASET_ID],
        # lambda a: "TRUE" if a[PointingDatasetBuilder.DOMINANT_HAND] == a[PointingDatasetBuilder.POINTING_HAND] else "FALSE"
    ])

    train_loader = DataLoader(dataset, args.batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))# [0:50]))
    validation_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(validation_indices))# [0:50]))
    test_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(test_indices))#[0:50]))

    print("  | {0} Model created with following HyperParams:\n{1}".format(architecture, '\n  |   '.join([f'{k}: {v if k != "input_features" else len(v)}' for k, v in hyperparams.items()])))
    # summary(model, (expected_sequence_length, len(hyperparams["input_features"])))

    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

    loss = model.loss_func
    optimiser = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.5)

    epoch_count = 100

    if not skip_training:
        _, output_dir = train_model(model, (train_loader, validation_loader), loss, optimiser, checkpoint_dir, epoch_count = epoch_count, last_checkpoint_path = checkpoint_path, plot_dir = checkpoint_dir, classification=False)
    else:
        output_dir = dirname(checkpoint_path)
        print("  | Skipping model training")

    hipfire_eval = {
        "PREDICTION": [],
        "ACTUAL": []
    }
    proximal_eval = {
        "PREDICTION": [],
        "ACTUAL": []
    }
    outstretched_eval = {
        "PREDICTION": [],
        "ACTUAL": []
    }
    
    cm = {
        "PREDICTION": [],
        "ACTUAL": []
    }

    model.eval()
    average_test_loss = 1_000_000
    running_tloss = 0
    with torch.no_grad(), Progress() as p_bar:
        t_task = p_bar.add_task(f"  | Evaluating Model on Testing Data.", total=len(test_loader))

        for i, tdata in enumerate(test_loader):
            tinputs, tlabels, tseq_lengths, annotations = tdata
            tinputs = tinputs.to("cuda:0")
            tlabels = tlabels.to("cuda:0")

            if padding:
                toutputs = model(tinputs, tseq_lengths)
            else:
                toutputs = model(tinputs)

            # excluding padded frames from loss calc if needed (derived from copilot generated code) and deriving labels for behaviour confusion matrices
            if padding:
                toutputs = toutputs.view(-1, toutputs.size(-1))  # Flatten outputs for loss calculation
                tlabels = tlabels[:, :toutputs.size(0), :].view(-1)
                toutputs_list = toutputs.to("cpu").numpy().tolist()
                tlabels_list = tlabels.to("cpu").numpy().tolist()
            else:
                tlabels = tlabels.view(-1)
                toutputs = toutputs.view(-1, toutputs.size(-1))
                toutputs_list = toutputs.to("cpu").numpy().tolist()
                tlabels_list = tlabels.view(-1).to("cpu").numpy().tolist()
            tloss = loss(toutputs, tlabels)
            running_tloss += tloss
            
            match annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1][0]:
                case "OUTSTRETCHED":
                    outstretched_eval["ACTUAL"].extend(tlabels_list)
                    outstretched_eval["PREDICTION"].extend(toutputs_list)
                case "PROXIMAL":
                    proximal_eval["ACTUAL"].extend(tlabels_list)
                    proximal_eval["PREDICTION"].extend(toutputs_list)
                case "HIP-FIRE":
                    hipfire_eval["ACTUAL"].extend(tlabels_list)
                    hipfire_eval["PREDICTION"].extend(toutputs_list)
            cm["ACTUAL"].extend(tlabels_list)
            cm["PREDICTION"].extend(toutputs_list)

            running_tloss += tloss
            p_bar.advance(t_task, advance=1)

    average_test_loss = running_tloss / (i+1)
    print(f"    | Loss - test: {average_test_loss:.6f}")

    batch_losses = pd.read_csv(join(output_dir, "TLoss.csv"), names=["Epoch", "Batch", "Loss"])
    validation_losses = pd.read_csv(join(output_dir, "VLoss.csv"), names=["Epoch", "Loss"])
    plot_stats({"Outstretched": outstretched_eval, "Proximal": proximal_eval, "HipFire": hipfire_eval, "Overall": cm}, batch_losses, validation_losses, output_dir)

def process_args():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",   help="Path to directory containing training data.")
    parser.add_argument("-i", "--input_features",           type=Path, nargs="+",   help="Paths to files containing input features",        default=None)
    parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing output features",         default=None)
    parser.add_argument("-e", "--export_dir",               type=Path, nargs="?",   help="Path to directory to save checkpoints",           default=None)
    parser.add_argument("-s", "--split",                    type=int,  nargs="?",   help="Percentage of trials for training.",              default=80)
    parser.add_argument("-c", "--cache_limit",              type=int,               help="Size of cache for trial data.",                   default=1024)
    parser.add_argument("-b", "--batch_size",               type=int,               help="Size of batches for training",                    default=128)
    parser.add_argument("-r", "--resample",                 type=int,  nargs="?",   help="Factor with which to downsample data.",           default=None)
    parser.add_argument("--training_epochs",                type=int,  nargs="?",   help="How many epochs to train for",                    default=100)
    parser.add_argument("--halving_rounds",                 type=int,  nargs="?",   help="How many halving rounds to run during parameter optimisation.",           default=5)
    parser.add_argument("--halving_ratio",                  type=float,nargs="?",   help="How much of the dataset to use during parameter tuning",           default=0.4)
    parser.add_argument("--halving_epochs",                 type=int,  nargs="?",   help="How many epochs during parameter tuning",         default=10)
    parser.add_argument("--halving_factor",                 type=float,nargs="?",   help="How much to decrease the budget for each preceeding halving round. Must be greater than 1.",         default=1.4)
    parser.add_argument("--learning_rate",                  type=float,nargs="?",   help="Learning rate for model training",                default=0.01)
    parser.add_argument("-1", "--predict_last_frame_only",                          help="Model predict last frame only?",                  default=False, action='store_const', const=True)
    parser.add_argument("--lstm",                                                   help="Use LSTM network",                                default=False, action='store_const', const=True)
    parser.add_argument("--tcn",                                                    help="Use TCN network",                                 default=False, action='store_const', const=True)
    parser.add_argument("--distribution",                                           help="Predict distribution rather than point values",   default=False, action='store_const', const=True)
    parser.add_argument("--resume",                                                 help="Pick-up from last run model",                     default=False, action='store_const', const=True)
    parser.add_argument("--checkpoint",                     type=Path, nargs="?",   help="Pick-up from a specific checkpoint",              default=None),
    parser.add_argument("--eval_only",                                              help="Load model provided with --checkpoint without continuing training and evaluate it.", default=False, action='store_const', const=True)
    args = parser.parse_args()

    checkpoint_dir = None
    checkpoint_path = None
    if args.checkpoint:
        if args.checkpoint.name.endswith(".pt"):
            checkpoint_path = args.checkpoint
        else:
            checkpoint_dir = args.checkpoint
    elif args.resume:
        last_trained_model_dir = sorted(listdir(args.export_dir), reverse=True)
        if len(last_trained_model_dir) < 1:
            print(f"Unable to locate any models in the provide export_dir: {args.export_dir}")
            parser.print_help()
            exit()
        checkpoint_dir = join(args.export_dir, last_trained_model_dir[0])

        checkpoint_path = sorted([d for d in listdir(checkpoint_dir) if d.endswith(".pt")], key=lambda f: int(f[7:-3]), reverse=True)
        if len(checkpoint_path) < 1:
            print("No prior checkpoint exists, will create new dir for output.")
            # empty_model_dir = last_trained_model_dir
            checkpoint_path = None
        else:
            checkpoint_path = join(checkpoint_dir, checkpoint_path[0])

    if checkpoint_dir is not None:
        args_file = join(checkpoint_dir, "args.txt")
        args = parser.parse_args([f'@{args_file}'])

    # if empty_model_dir:
    #     rmdir(empty_model_dir)

    input_feature_lists = []
    if args.input_features:
        for feature_list_path in args.input_features:
            input_features = []
            if isfile(feature_list_path):
                with open(feature_list_path, 'r') as input_features_file:
                    for line in input_features_file:
                        input_features.append(line.rstrip("\n"))
            if len(input_features) > 0:
                input_feature_lists.append(input_features)
    
    if len(input_feature_lists) < 1:
        parser.exit(1, f"Unable to locate input feature lists at given path/s: {args.input_features}")

    output_features = []
    if args.output_features :
        if isfile(args.output_features):
            with open(args.output_features, 'r') as output_features_file:
                for line in output_features_file:
                        output_features.append(line.rstrip("\n"))
        else:
            print("Unable to locate output features file")

    if args.export_dir is None:
        print("Export dir not given.")
        parser.print_help()
        exit(1)

    architecture = "LSTM" if args.lstm or not args.tcn else "TCN"
    expected_trial_length = 450

    if architecture == "TCN":
        for feature_list in input_feature_lists:
            if "Frame" in feature_list:
                feature_list.remove("Frame")
            if "Time" in feature_list:
                feature_list.remove("Time")

    if checkpoint_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_dir = join(args.export_dir, f'{timestamp}-{architecture}-Prediction')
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
