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

# Provide ability to pass in multiple datasets to load, will need to update Pointing dataset for this.

### Models

## Can change to bayesian using:
# 1:  Bayesian-torch (bayesian by backpropogation), just call function from lib to convert model to use distributions for weights and outputs
# 2:  Have model predict mean and variance for Gaussians representing the ray pitch and yaw, then use a loss function which samples from the prediction to see if the actual ray is likely.
# Only downsides are that these will only produce unimodal distributions, but should help to cover spread due to pose uncertainty.
class LSTMPointingPrediction(nn.Module):
   def __init__(self, input_size, output_distribution, device, hidden_size, lstm_layers, fcn_layers, fcn_width, dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.output_distribution = output_distribution
        self.output_channels = 4 if output_distribution else 2 # 2x2 for distribution (mean and std.dev. for yaw and pitch) or 2x1 for point values (yaw and pitch)
        self.hidden_size = hidden_size
        self.num_layers = lstm_layers
        self.name = "LSTM"
        self.output_window_size = -1
        
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=lstm_layers, batch_first=True, device=device, bidirectional=False, dropout=dropout)
        
        if fcn_layers < 2:
            self.fc = nn.Linear(fcn_width, self.output_channels, device=device)
        else:
            seq = [nn.Linear(hidden_size, fcn_width, device=device)]
            if fcn_layers > 2:
                seq.extend([nn.Linear(fcn_width, fcn_width, device=device) for _ in range(fcn_layers-2)])
            self.fc = nn.Sequential(*seq, nn.Linear(fcn_width, self.output_channels, device=device))

   def forward(self, x, seq_lengths=None):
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

        if self.output_distribution:
            mean = out[..., 0][..., None]
            
            # ensure we always obtain a positive value for the std
            std = torch.clamp(out[..., 1][..., None], min=0.01)
            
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
    def __init__(self, in_channels, channel_base, out_channels, output_distribution, window_size, predicted_frames, depth, kernel_size, device, dilation_base=2, residual_blocks=False, one_by_one_conv=False, dropout=0.2):
        super().__init__()
        self.name = "TCN"
        self.output_distribution
        layers = []
        mid_layer = (depth-1) / 2
        layer_in = in_channels
        for i in range(depth):
            dilation_size = dilation_base ** i
            padding = (kernel_size-1) * dilation_size
            layer_out = channel_base // int(np.abs(mid_layer - i)+1)# if i < depth else window_size
            print(f"Block-{i}, in_channels: {layer_in}, channel_base: {layer_out}, dilation: {dilation_size}, kernel: {kernel_size}, padding: {padding}")
            layers.append(TCNBlockLayer(layer_in, layer_out, kernel_size, stride=1, dilation=dilation_size,
                                     padding=padding, dropout=dropout, device=device))
            layer_in = layer_out
        # layers.append(nn.Conv1d(layer_out, layer_out, 1, device=device))
        print(f"Decoder, window_size = {window_size}, last_layer_channels: {layer_out}, last_layer_size: {layer_out*window_size}, output: ({predicted_frames}, {out_channels})")
        self.decoder = nn.Sequential(nn.Flatten(), nn.Linear(layer_out*window_size, layer_out, device=device), nn.Linear(layer_out, out_channels*predicted_frames, device=device), nn.Unflatten(1, (predicted_frames, out_channels)))
        self.network = nn.Sequential(*layers)

    def forward(self, x, features_first=False):
        # print(f"Model Input Tensor shape: {x.shape}")
        if not features_first:
            x = x.transpose(1,2)
        
        res = self.network(x)
        # print(f"Blocks Output Tensor shape: {res.shape}")
        
        res = self.decoder(res)

        if self.output_distribution:
            mean = res[..., 0][..., None]
            
            # ensure we always obtain a positive value for the std
            std = torch.clamp(res[..., 1][..., None], min=0.01)
            
            res = torch.distributions.Normal(mean, std)

        # print(f"Model Output Tensor shape: {res.shape}")
        return res


### Logic
def negative_log_likelihood_loss(observations, dists):
    return -dists.log_prob(observations).sum()

def main(checkpoint_dir, resample, architecture, expected_sequence_length, input_features, output_features, hyperparams, skip_training, checkpoint_path, args):
    print(f"{basename(checkpoint_dir)} (PID: {getpid()}) - {torch.cuda.is_available()}")
    print(f"  | Using {len(input_features)} input features")

    trial_extraction_log_file = join(checkpoint_dir if checkpoint_path is None else dirname(checkpoint_path), "trial_extraction_logs.tsv")
    gap_fill_log_file = join(checkpoint_dir if checkpoint_path is None else dirname(checkpoint_path), "gap_fill_logs.tsv")

    data_cache = OrderedDict()
    # TODO: We want to ignore any left handed pointing trials (since all data is mirrored, all trials have a right handed copy), then we can just train on the pointing hand, torso, and head features, reducing model input and hopefully complexity. Otherwise it needs to estimate direction with both hands.
    trials = PointingDatasetBuilder.__fetchtrials__(args.training_data_dir)
    with Progress() as p_bar:
        c_task = p_bar.add_task(f"Initialising data cache", total=len(trials))
        for trial_key, (trial_file, trial_annotations) in trials.items():
            df = pd.read_csv(trial_file)
            if df is None:
                print(f"Unable to locate trial: {trial_key}")
                continue
            data_cache[trial_key] = df.copy(deep=True)
            p_bar.advance(c_task)

    model = None
    model_builder = None
    match architecture:
        case "LSTM":
            model_builder = lambda params: (
                True, 
                lambda df, trial_key: drop_nan(df, params["input_features"], output_features, log=(gap_fill_log_file, trial_key)),
                LSTMPointingPrediction(len(params["input_features"]), args.distribution, 'cuda', params["hidden_size"], params["lstm_layers"], params["fcn_layers"], params["fcn_width"])
            )
        case "TCN":
            model_builder = lambda params: (
                False, 
                lambda df, trial_key: fill_nan(df, params["input_features"], output_features, 450, log=(gap_fill_log_file, trial_key)),
                TCNPointingPrediction(len(params["input_features"]), params["channel_base"], params["out_channels"], args.distribution, params["window_size"], params["predicted_frames"], params["depth"], params["kernel_size"], "cuda", dilation_base=params["dilation_base"], residual_blocks=params["residual_blocks"], one_by_one_conv=params["one_by_one_conv"])
            )
    
    if not skip_training and checkpoint_path is None:
        hyperparams, model = hyperparam_grid_search(model_builder, args.batch_size, expected_sequence_length, input_features, output_features, args, checkpoint_dir, architecture, cache=data_cache)
    
    output_channels = hyperparams["output_channels"]
    output_length = hyperparams.get("output_length", -1)

    match architecture:
        case "LSTM":
            if model is None:
                padding, model = model_builder(hyperparams)
            padding = True
            nan_strategy = lambda df, trial_key: drop_nan(df, hyperparams["input_features"], output_features, log=(gap_fill_log_file, trial_key))
        case "TCN":
            if model is None:
                model = model_builder(hyperparams)
            padding = False
            nan_strategy = lambda df, trial_key: fill_nan(df, hyperparams["input_features"], output_features, log=(gap_fill_log_file, trial_key))
    
    # dataset construction (dataframes are loaded lazily (only when needed) and cached (can limit number loaded, exchanging mem usage for CPU))
    resample = resample if resample else 1
    dataset_builder = PointingDatasetBuilder(
        args.training_data_dir,
        data_cache,
        nan_strategy,
        lambda df, trial_key: get_features(df, hyperparams["input_features"], output_features, expected_sequence_length if architecture == "LSTM" else None, log=(trial_extraction_log_file, trial_key)), 
        hyperparams.get("predicted_frames", -1), 
        hyperparams.get("window_size", -1), 
        args.cache_limit,
        pointing_only=True,
        sample_rate=resample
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

    print("  | {0} Model created with following HyperParams:\n{1}".format(architecture, '\n  |   '.join([f'{k}: {v}' for k, v in hyperparams.items()])))
    # summary(model, (expected_sequence_length, len(hyperparams["input_features"])))

    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

    loss = negative_log_likelihood_loss if args.distribution else torch.nn.MSELoss()
    optimiser = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

    epoch_count = 100

    if not skip_training:
        _, output_dir = train_model(model, (train_loader, validation_loader), loss, optimiser, checkpoint_dir, padding, epoch_count = epoch_count, last_checkpoint_path = checkpoint_path, plot_dir = checkpoint_dir)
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
                toutputs_list = torch.argmax(toutputs.to("cpu"), dim=1).numpy().tolist()
                tlabels_list = tlabels.to("cpu").numpy().tolist()
            else:
                tlabels = tlabels.view(-1)
                toutputs = toutputs.view(-1, toutputs.size(-1))
                toutputs_list = torch.argmax(toutputs.to("cpu"), dim=-1).numpy().tolist()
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

def train_one_epoch(epoch_index, loss_fn, training_loader, optimizer, model, checkpoint_dir, padded_data=False):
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
        for i, data in enumerate(training_loader):
            # Each 'data' return is a tuple of batched input features, labels, sequence lengths (if padded), and annotations
            inputs, labels, seq_lengths, _ = data
            inputs = inputs.to("cuda:0")
            labels = labels.to("cuda:0")
            
            optimizer.zero_grad()

            # Make predictions for this batch
            if padded_data:
                outputs = model(inputs, seq_lengths)
            else:
                outputs = model(inputs)

            # unpack output if required (derived from copilot generated code)
            if padded_data:
                # Mask to identify valid (non-padded) values
                mask = torch.arange(outputs.size(1)).expand(len(seq_lengths), outputs.size(1)) < seq_lengths.unsqueeze(1)
                mask = mask.unsqueeze(-1).expand_as(outputs)

                # Compute the loss only for valid values
                outputs = outputs[mask].view(-1, outputs.size(-1))  # Flatten outputs for loss calculation
                labels = labels[mask[:, :, 0]].view(-1)
            else:
                outputs = outputs.view(-1, outputs.size(-1))
                labels = labels.view(-1)

            # Compute the loss and its gradients
            # print(f"Calculating loss, output shape: {outputs.shape}, labels shape: {labels.shape}")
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

def train_model(model: nn.Module, datasets, loss_fn, optimizer, checkpoint_dir, padding, epoch_count = 50, last_checkpoint_path = None, plot_dir = None, epsilon = None, patience = 20):
    first_epoch_num = 0
    if last_checkpoint_path is not None:
        checkpoint_dir = dirname(last_checkpoint_path)
        first_epoch_num = int(basename(last_checkpoint_path)[7:-3]) + 1

    best_vloss = 1_000_000.
    last_vloss = []
    for epoch_number in range(first_epoch_num, epoch_count):
        print(f'  | EPOCH {epoch_number}/{epoch_count}')

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_number, loss_fn, datasets[0], optimizer, model, checkpoint_dir, padding)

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

                if padding:
                    voutputs = model(vinputs, vseq_lengths)
                else:
                    voutputs = model(vinputs)

                # excluding padded data from loss calcs (derived from copilot generated code)
                if padding:
                    voutputs = voutputs.view(-1, voutputs.size(-1))
                    vlabels = vlabels[:, :voutputs.size(0), :].view(-1)
                    voutputs_list = torch.argmax(voutputs.to("cpu"), dim=1).numpy().tolist()
                    vlabels_list = vlabels.to("cpu").numpy().tolist()
                else:
                    vlabels = vlabels.view(-1)
                    voutputs = voutputs.view(-1, voutputs.size(-1))
                    voutputs_list = torch.argmax(voutputs.to("cpu"), dim=-1).numpy().tolist()
                    vlabels_list = vlabels.view(-1).to("cpu").numpy().tolist()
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

####  Data loading and pre-processing  ####
def save_logs(log, level, msg):
    if log is not None:
        with open(log[0], 'a') as gap_fill_logs:
            gap_fill_logs.write(f"{level}\t{log[1]}\t{msg}\n")

def pad(df, expected_sequence_length, axis=0, columns=None, dtype=np.float32):
        padding = np.zeros((expected_sequence_length-df.shape[0] if axis == 0 else df.shape[0], df.shape[1] if columns is None else len(columns)), dtype=dtype)
        padding.fill(0.)
        if axis == 0:
            padding = pd.DataFrame(padding, columns=df.columns.copy())
        else:
            padding = pd.DataFrame(padding, columns=columns, index=df.index.copy())
        if axis == 0 and padding.shape[0] == df.shape[0]:
            padded = padding
        else:
            padded = pd.concat([df, padding], ignore_index=False, axis=axis)
        return padded

def drop_nan(df, in_features, out_features, log):
    features_in_dataset = [f for f in in_features if f in df]
    missing_features = list(set(in_features) - set(features_in_dataset))
    if len(missing_features) > 0:
        # input_frame = pad(input_frame, 1, missing_features)
        save_logs(log, "ERROR", f"Features are missing: {missing_features}")
        return None
    
    return df

def fill_nan(df, in_features, out_features, expected_sequence_length, log):
    features_in_dataset = [f for f in in_features if f in df]
    missing_features = list(set(in_features) - set(features_in_dataset))
    if len(missing_features) > 0:
        # input_frame = pad(input_frame, 1, missing_features)
        # print(f"Trial is missing features {log[1]}")
        save_logs(log, "ERROR", f"Features are missing: {missing_features}")
        return None
    
    if df.shape[0] < expected_sequence_length:
        missing_rows = expected_sequence_length - df.shape[0]
        missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=np.float64)
        missing_rows = pd.DataFrame(missing_rows, columns=df.columns)
        df = pd.concat(df, missing_rows, axis=0)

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
        return None
    # If we are batching we want data to be padded to the same length, e.g. all sequences in the batch must have the same length
    
    return df

# How to extract features and labels from the data
def get_features(dataframe, in_features, out_features, expected_sequence_length, log=None):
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

    if "POINTING_PHASE" in out_features:
        phase = filtered_dataframe.loc[:, "POINTING_PHASE"].values #.astype('int16').values
        shape_logs.append(f"output length prior to dataframe {phase.shape}")
        encoded_phase = np.zeros((filtered_dataframe.shape[0]), dtype=np.int64)
        encoded_phase[(phase[:] != "HOLD_PHASE") & (phase[:] != "START_PHASE")] = 0
        encoded_phase[(phase[:] == "START_PHASE")] = 1
        encoded_phase[(phase[:] == "HOLD_PHASE")] = 2
        output_frame = pd.DataFrame(encoded_phase, columns=["POINTING_PHASE"], index=filtered_dataframe.index.copy())
    else:
        output_frame = filtered_dataframe.loc[:, out_features]
    output_frame = output_frame.astype('int64')
    shape_logs.append(f"output frame shape {phase.shape}")

    input_frame = filtered_dataframe.loc[:, in_features]

    if expected_sequence_length is not None and sequence_length < expected_sequence_length:
        input_frame = pad(input_frame, expected_sequence_length)
        output_frame = pad(output_frame, expected_sequence_length, dtype=np.int64)
        save_logs(log, "WARNING", f"Window padded as frame count ({sequence_length}) doesn't match expected sequence length ({expected_sequence_length})")

    float64_cols = list(input_frame.select_dtypes(include='float64'))
    if len(float64_cols) > 0:
        input_frame[float64_cols] = input_frame.loc[:, float64_cols].astype('float32')

    shape_logs.append(f"input frame shape post float64 => float32 conversion {input_frame.shape}")
    
    if input_frame.shape[0] != output_frame.shape[0]:
        print(f"Somehow the features ({input_frame.shape[0]}) and labels ({output_frame.shape[0]}) dataframes have different lengths... raw frame: {dataframe.shape}, filtered frame: {filtered_dataframe.shape}", "\n".join(shape_logs))
        save_logs(log, "ERROR", f"Input Frame ({input_frame.shape[0]}) and Output Frame ({output_frame.shape[0]}) have different lengths...")
        return None, None, None
    # print(input_frame.dtypes, output_frame.dtypes)
    nan_input_cols = np.any(np.isnan(input_frame), axis=0)
    nan_output_cols = np.any(np.isnan(output_frame), axis=0)
    if np.any(nan_input_cols) or np.any(nan_output_cols):
        print(f"Either the input or output contains fields with missing values. Input - {np.sum(nan_input_cols)} cols, Output - {np.sum(nan_output_cols)} cols")
        save_logs(log, "ERROR", f"Either the input or output contains fields with missing values. Input - {np.sum(nan_input_cols)} cols, Output - {np.sum(nan_output_cols)} cols")
        return None, None, None
    
    float64_cols = list(input_frame.select_dtypes(include='float64'))
    if len(float64_cols) > 0:
        save_logs(log, "WARNING", f"Features with `Double' dtype are present even after converting to `Float'... {float64_cols}")

    return (input_frame.loc[:, in_features].values, output_frame.values, sequence_length)

# TODO: Adjust to a randomly sampled Halving grid search.
#  1. Sample across randomly sampled points (defined by n_samples), where model params are given as distributions.
#  2. train initially on small subset of data (say 5%)
#  3. select top 50% of feature selections, based on cross validation loss
#  4. rerun with current half of selections on twice the data
#  5. repeat until final feature
#  6. May want to limit epochs, as may run indefinately...
def hyperparam_grid_search(model_builder, batch_size, expected_sequence_length, input_features, output_features, dataset_args, checkpoint_dir, nan_strategy, cache: OrderedDict, epsilon=5e-3):
    # ensure meta-param gridsearch is consistent between runs if using randomly sampled data
    prng = np.random.RandomState(314159)
    model_tuning_dir = join(checkpoint_dir, "Tuning")
    if not isdir(model_tuning_dir):
        mkdir(model_tuning_dir)
    feature_processing_log_file = join(model_tuning_dir, "trial_extraction_logs.tsv")
    gap_filling_log_file = join(model_tuning_dir, "gap_filling_logs.tsv")
    dataset_parameter_keys = set(["input_features", "window_size", "predicted_frames", "window_overlap"])

    def get_feature_subsets(subset_lengths, samples):
        grid = []
        for s in subset_lengths:
            if s < len(input_features):
                # diff = len(input_features) - s
                # n = diff * samples
                grid.extend([prng.choice(input_features, s, replace=False).tolist() for _ in range(samples)])
            else:
                grid.append(input_features)
        return grid

    def search_grid(grid, last_grid_idx, best_loss, default_hyperparams, grid_name):
        hyperparams = None
        optimal_model = None
        previous_hp = {}
        dataset = None
        for hpg_idx, hp in enumerate(grid[last_grid_idx:]):
            # try:
                hp = hp | default_hyperparams
                if "predict_last_frame" in hp and hp["predict_last_frame"]:
                    hp["predicted_frames"] = hp["window_size"] - hp["window_overlap"]
                elif "predicted_frames" in hp:
                    del hp["predicted_frames"]
                print(f"    | HyperParams-{hpg_idx}: {hp}")
                different_params = [k for k in dataset_parameter_keys if k not in previous_hp or hp[k] != previous_hp[k]]
                if len(different_params) > 0:
                    resample = dataset_args.resample if dataset_args.resample else 1
                    dataset = PointingDatasetBuilder(
                        dataset_args.training_data_dir, 
                        cache,
                        lambda df, trial_key: drop_nan(df, hp["input_features"], output_features, log=(gap_filling_log_file, trial_key)) if nan_strategy == "LSTM" else fill_nan(df, hp["input_features"], output_features, hp.get("window_size", None), log=(gap_filling_log_file, trial_key)),
                        lambda df, trial_key: get_features(df, hp["input_features"], output_features, expected_sequence_length if nan_strategy == "LSTM" else None, log=(feature_processing_log_file, trial_key)), 
                        hp.get("predicted_frames", -1), 
                        hp.get("window_size", -1),
                        dataset_args.cache_limit,
                        pointing_only=True,
                        sample_rate=resample
                    )
                    print(f"    | Building Dataset with new parameters.")
                    
                    with Progress() as p_bar:
                        dataset = dataset.build(progress_bar=p_bar)
                else:
                    print(f"    | Reusing dataset as no relevant parameters adjusted.")
                previous_hp = {**hp}

                # grab half the dataset, ensuring we keep trials which belong to important / undersampled gestures, then perform leave p out cross validation (creating folds of train-validate data wherein a subset of participants and targets are omitted).
                
                print(f"    | Splitting Dataset (50:50) for Cross Validation.")
                cv_folds = dataset.cv_split_dataset(
                    4, 
                    [
                        lambda a: a[PointingDatasetBuilder.PARTICIPANT],
                        lambda a: a[PointingDatasetBuilder.CLUSTER]
                    ], 
                    (0.4, lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1] != "OUTSTRETCHED" and a[PointingDatasetBuilder.BEHAVIOUR_INFO][0] != "OCCLUDED")
                )

                # We want 2 folds, but doing so will result in training set having about a third the size of the validation set, since removing multiple independent groups, e.g. participant and target.
                # So we instead generate 4 folds, which should be more reasonable in terms of distribution, and then just run the first 2.
                cv_folds = cv_folds[:2]

                cv_loss = []
                for i, (train_indices, validate_indices, fields) in enumerate(cv_folds):
                    print(f"    |\n    | Leave P Out Fold {i+1} / {len(cv_folds)} (T:{train_indices.shape[0]}, V:{validate_indices.shape[0]})\n      | {fields}")

                    model = make_model(hp)
                    optimiser = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
                    train_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))
                    validate_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(validate_indices))

                    v_loss, _ = train_model(model, (train_dataset, validate_dataset), loss, optimiser, None, padding, epoch_count, epsilon = epsilon, patience=3)
                    cv_loss.append(v_loss)
                avg_cv_loss = np.nanmean(cv_loss)
                with open(join(checkpoint_dir, f"{grid_name}_grid.log"), 'a') as hpg_log:
                    hpg_log.write(f"{hpg_idx},{avg_cv_loss}\n")

                if avg_cv_loss < best_loss:
                    print(f"    | New Optimal {grid_name} Identified (Last Best: {best_loss:.4f} Vs New Best: {avg_cv_loss:.4f})")
                    best_loss = avg_cv_loss
                    optimal_model = model
                    optimal_model.eval()
                    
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
                    
                    with torch.no_grad(), Progress() as p_bar:
                        t_task = p_bar.add_task(f"  | Evaluating Model on Testing Data.", total=len(validate_dataset))

                        for i, tdata in enumerate(validate_dataset):
                            tinputs, tlabels, tseq_lengths, annotations = tdata
                            tinputs = tinputs.to("cuda:0")
                            tlabels = tlabels.to("cuda:0")

                            if padding:
                                toutputs = model(tinputs, tseq_lengths)
                                toutputs = toutputs.view(-1, toutputs.size(-1))  # Flatten outputs for loss calculation
                                tlabels = tlabels[:, :toutputs.size(0), :].view(-1)
                                toutputs_list = torch.argmax(toutputs.to("cpu"), dim=1).numpy().tolist()
                                tlabels_list = tlabels.to("cpu").numpy().tolist()
                            else:
                                toutputs = model(tinputs)
                                toutputs = toutputs.view(-1, toutputs.size(-1))
                                tlabels = tlabels.view(-1)
                                toutputs_list = torch.argmax(toutputs.to("cpu"), dim=-1).numpy().tolist()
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
                            with open(join(model_tuning_dir, f'VRMSLE.csv'), 'a') as validation_logs:
                                rmsle = root_mean_squared_log_error(tlabels_list, toutputs_list)
                                validation_logs.write(f"{grid_name},E{i},{rmsle:.6f}\n")
                            p_bar.advance(t_task)
                        plot_stats({"Outstretched": outstretched_eval, "Proximal": proximal_eval, "HipFire": hipfire_eval, "Overall": cm}, None, None, model_tuning_dir)
                    hyperparams = {k: v for k, v in hp.items()}
                    feature_file  = join(checkpoint_dir, f"{grid_name}.json")
                    with open(feature_file , 'w') as hpf:
                        json.dump(hyperparams, hpf)
            # except Exception as e:
            #     print(f"    | Failed to process current hyperparameters due to {e}")
        return hyperparams, optimal_model

    # meta_params
    epoch_count = 10
    hyperparams = {}
    default_hyperparams = {}
    
    
    loss = torch.nn.MSELoss()
    default_hyperparams["output_channels"] = len(output_features)
    
    feature_size = len(input_features)
    input_feature_grid = get_feature_subsets([feature_size, *prng.choice(np.arange(feature_size//2, feature_size-2), size=6, replace=False).tolist()], 4)
    if model_arch == "LSTM":
        ## LSTM
        # todo, move to builder, ideally there should be no model specific logic required here
        hyperparam_grid = {
            # parameter - ((sample_ranges), num_samples)
            "input_features": input_feature_grid,
            "hidden_size": sorted(prng.choice(np.arange(8, 64, dtype=int), size=8, replace=False).tolist(), reverse=True),
            "lstm_layers": sorted(prng.choice(np.arange(2, 16, dtype=int), size=8, replace=False).tolist(), reverse=True),
            "fcn_layers": sorted(prng.choice(np.arange(2, 8, dtype=int), size=4, replace=False).tolist(), reverse=True),
            "fcn_width": sorted(prng.choice(np.arange(8, 128, dtype=int), size=8, replace=False).tolist(), reverse=True)
        }
        make_model = lambda hp: LSTMPointingClassifier(len(hp["input_features"]), hp["output_channels"], "cuda", hp["hidden_size"], hp["lstm_layers"], hp["fcn_layers"], hp["fcn_width"])
        padding = True
    else:
        ## TCN
        hyperparam_grid = {
            # parameter - ((sample_ranges), num_samples)
            "input_features": input_feature_grid,
            "window_overlap": [2,1],
            "window_size": sorted(prng.choice(np.arange(np.max([2, 10 // (dataset_args.resample if dataset_args.resample is not None else 1)]), np.max([6, 20 // (dataset_args.resample if dataset_args.resample is not None else 1)]), dtype=int), size=16, replace=False).tolist(), reverse=True),
            "channel_base": sorted([2**x for x in range(6,9)], reverse=True),
            "kernel_size": sorted(prng.choice(np.arange(6, 24, dtype=int), size=4, replace=False).tolist(), reverse=True),
            "dilation_base": sorted(list(range(2,4)), reverse=True),
            "depth": sorted(list(range(2,5)), reverse=True),
            "residual_blocks": [False],
            "one_by_one_conv": [False]
        }
        make_model = lambda hp: TCNPointingClassifier(len(hp["input_features"]), hp["channel_base"], hp["output_channels"], hp["window_size"], hp.get("predicted_frames", hp["window_size"]), hp["depth"], hp["kernel_size"], "cuda", dilation_base=hp["dilation_base"], residual_blocks=hp["residual_blocks"], one_by_one_conv=hp["one_by_one_conv"])
        padding = False

    best_validation_loss = 1_000_000
    last_grid_idx=0
    features_file = join(checkpoint_dir, "features.json")
    hyperparams_file = join(checkpoint_dir, "hyperparams.json")
    hpg_file = join(checkpoint_dir, "hyperparam_grid.json")
    fg_log_file = join(checkpoint_dir, "features_grid.log")
    
    if isfile(hpg_file):
        hyperparam_grid = {}
        with open(hpg_file, 'r') as hpg_json:
            hyperparam_grid = json.load(hpg_json)
    else:
        with open(hpg_file, 'w') as hpg_json:
            json.dump(hyperparam_grid, hpg_json, cls=json_serialize)

    if isfile(fg_log_file):
        fg_logs = pd.read_csv(fg_log_file, index_col=0, names=["vloss"])["vloss"].values
        best_validation_loss = np.nanmin(fg_logs)
        last_grid_idx = fg_logs.shape[0]
        if isfile(features_file):
            with open(features_file) as f_file:
                optimal_input_features = json.load(f_file)["input_features"]

    # We want to process the input features first with the simplest model before proceeding to refine a more complicated model.
    feature_grid = [dict(zip(hyperparam_grid.keys(), v)) for v in product(hyperparam_grid["input_features"], *[[v[-1]] for k, v in hyperparam_grid.items() if k != "input_features"])]
    print(f"  | Performing Feature Optimisation (n={len(feature_grid)})")
    oif, _ = search_grid(feature_grid, last_grid_idx, best_validation_loss, default_hyperparams, "features")
    if oif is not None:
        optimal_input_features = oif["input_features"]

    if isfile(hyperparams_file):
        with open(hyperparams_file, 'r') as f_file:
            processed_parameters = json.load(f_file)
        print(f"  | Previous Processed Parameters Loaded: {processed_parameters}")
    else:
        processed_parameters = { "input_features": optimal_input_features }
        with open(hyperparams_file, 'w') as f_file:
            json.dump(processed_parameters, f_file)

    # Linear search
    print("  | Performing Linear Search Hyper-parameter Optimisation For Remaining Features")
    final_model = None
    for parameter_key in hyperparam_grid.keys():
        if parameter_key in processed_parameters:
            print(f"  | {parameter_key} already processed ({processed_parameters[parameter_key]}), skipping...")
            continue

        hpg_log_file = join(checkpoint_dir, f"{parameter_key}_grid.log")
        current_parameter = hyperparam_grid[parameter_key]
        unprocessed_parameters = {k: v[0] for k, v in hyperparam_grid.items() if k != parameter_key and k not in processed_parameters}
        if len(current_parameter) < 2:
            processed_parameters[parameter_key] = current_parameter[0].copy()
            print(f"    | {parameter_key} only has one option, skipping and defaulting to: {processed_parameters[parameter_key]}")
            continue

        print(f"  | Performing Hyper-parameter Optimisation for {parameter_key} (n={len(current_parameter)})")
        if isfile(hpg_log_file):
            hpg_logs = pd.read_csv(hpg_log_file, index_col=0, names=["vloss"])["vloss"].values
            best_validation_loss = np.nanmin(hpg_logs)
            last_grid_idx = hpg_logs.shape[0]
            print(f"    | {parameter_key} processing previously attempted ({last_grid_idx} interation/s)")
        else:
            best_validation_loss = 1_000_000
            last_grid_idx = 0
        
        print(f"  | Performing Hyper-parameter Optimisation for {parameter_key} (n={len(current_parameter)})")
        current_grid = [processed_parameters | unprocessed_parameters | {parameter_key: v} for v in current_parameter]
        if last_grid_idx == len(current_grid):
            optimal_feature_params = join(checkpoint_dir, f"{parameter_key}.json")
            print(f"    | {parameter_key} previously processed but not saved. Fetching optimal value from: {optimal_feature_params}")
            with open(optimal_feature_params, 'r') as optimal_feature_file:
                optimal_feature_value = json.load(optimal_feature_file)
                processed_parameters[parameter_key] = optimal_feature_value[parameter_key]
                print(f"    | Setting {parameter_key} to loaded optimal value: {processed_parameters[parameter_key]}")
            continue

        hp, final_model = search_grid(current_grid, last_grid_idx, best_validation_loss, default_hyperparams, parameter_key)
        if hp is not None:
            processed_parameters[parameter_key] = hp[parameter_key]
        else:
            processed_parameters[parameter_key] = hyperparam_grid[parameter_key][0]
            print(f"    | Unable to find optimal value for model parameter '{parameter_key}', setting to default: {processed_parameters[parameter_key]}.")

        with open(hyperparams_file, 'w') as f_file:
            json.dump(processed_parameters, f_file)

    return processed_parameters, final_model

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

def process_args():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",     help="Path to directory containing training data.")
    parser.add_argument("-i", "--input_features",           type=Path, nargs="?",   help="Path to file containing list of input features",  default=None)
    parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing list of output features", default=None)
    parser.add_argument("-e", "--export_dir",               type=Path, nargs="?",   help="Path to directory to save checkpoints",           default=None)
    parser.add_argument("-s", "--split",                    type=int,  nargs="?",   help="Percentage of trials for training.",              default=80)
    parser.add_argument("-c", "--cache_limit",              type=int,               help="Size of cache for trial data.",                   default=1024)
    parser.add_argument("-b", "--batch_size",               type=int,               help="Size of batches for training",                    default=128)
    parser.add_argument("-r", "--resample",                 type=int,  nargs="?",   help="Factor with which to downsample data.",           default=None)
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
        hyperparam_file = join(checkpoint_dir, "param.json")
        if isfile(hyperparam_file):
            with open(hyperparam_file, 'r') as hpf:
                hyperparams = json.load(hpf)

    # if empty_model_dir:
    #     rmdir(empty_model_dir)

    input_features = []
    if args.input_features and isfile(args.input_features):
        with open(args.input_features, 'r') as input_features_file:
            for line in input_features_file:
                input_features.append(line.rstrip("\n"))

    output_features = []
    if args.output_features :
        if isfile(args.output_features):
            with open(args.output_features, 'r') as output_features_file:
                for line in output_features_file:
                        output_features.append(line.rstrip("\n"))
        else:
            print("Unable to locate output features file")

    hyperparams = {
        "input_features": input_features,
        "output_channels": 3,
        "hidden_size": 16,
        "lstm_layers": 16,
        "fcn_layers": 2,
        "fcn_width": 15,
    }
    
    if args.export_dir is None:
        print("Export dir not given.")
        parser.print_help()
        exit(1)

    architecture = "LSTM" if args.lstm or not args.tcn else "TCN"
    expected_sequence_length = 450 // args.resample if args.resample else 450

    if architecture == "TCN":
        if "Frame" in input_features:
            input_features.remove("Frame")
        if "Time" in input_features:
            input_features.remove("Time")

    if checkpoint_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_dir = join(args.export_dir, f'{timestamp}-{architecture}-Prediction')
        mkdir(checkpoint_dir)
        with open(join(checkpoint_dir, "args.txt"), "w") as args_file:
            args_file.write('\n'.join(sys.argv[1:]))

    return checkpoint_dir, args.resample, architecture, expected_sequence_length, input_features, output_features, hyperparams, args.eval_only, checkpoint_path, args

if __name__ == '__main__':
    checkpoint_dir, resample, architecture, expected_sequence_length, input_features, output_features, hyperparams, skip_training, checkpoint_path, args = process_args()
    try:
        main(checkpoint_dir, resample, architecture, expected_sequence_length, input_features, output_features, hyperparams, skip_training, checkpoint_path, args)
    except Exception as pkmn_ex:
        trace_file = join(checkpoint_dir, "err.log")
        print(f"Unexpected error encountered. Writing trace to: {trace_file}")
        tb = traceback.format_exception(pkmn_ex)
        with open(trace_file, 'a') as err_file:
            err_file.writelines(tb)
            err_file.write("\n")
        print('\n'.join(tb))