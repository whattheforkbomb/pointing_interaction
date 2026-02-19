## Util
import traceback
import sys
import argparse
import datetime
from rich.progress import Progress
from datetime import datetime
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import json
# from torchsummary import summary

## Data
from os.path import isfile, isdir, join, dirname, basename
from os import getpid, mkdir, listdir, remove
from pathlib import Path
from collections import OrderedDict
import numpy as np
import pandas as pd
from itertools import product
from ml.common.pointing_dataset import PointingDatasetBuilder
from ml.common.core_model_training import pad, save_logs, fill_nan, drop_nan, negative_log_likelihood_loss, halving_random_parameter_search, train_model, TCNBlockLayer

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
class LSTMPointingRecognition(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "hidden_size", "lstm_layers", "fcn_layers", "fcn_width", "output_channels"])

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
    
    def calc_loss(self, labels, predictions):
        return self._loss_func(labels, predictions)
    
    def from_hyperparams(self, **hyperparams):
        self._built = False
        invalid_params = []
        for k, v in hyperparams.items():
            if k in LSTMPointingRecognition._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_channels":
                        # TODO: Double check the weights used
                        if v == 1:
                            self.__dict__["_loss_func"] = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array([7], dtype=np.float32), device='cuda'))
                        else:
                            self.__dict__["_loss_func"] = torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array([0.4717283951, 1, 1.2], dtype=np.float32), device='cuda'))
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

        if self._fcn_layers > 1:
            hidden_to_fcn = nn.Linear(self._hidden_size, self._fcn_width, device=self.device)
            nn.init.xavier_uniform_(hidden_to_fcn.weight)
            nn.init.zeros_(hidden_to_fcn.bias)
            seq = []
            if self._fcn_layers > 2:
                for _ in range(self._fcn_layers-2):
                    fcn_layer = nn.Linear(self._fcn_width, self._fcn_width, device=self.device)
                    nn.init.xavier_uniform_(fcn_layer.weight)
                    nn.init.zeros_(fcn_layer.bias)
                    seq.append(fcn_layer)
            self.fc = nn.Sequential(*seq, self.fc)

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
        return out

    def nan_strategy(self, input_features, output_features, gap_fill_log_file, expected_trial_length,):
        return lambda df, trial_key, phase_frame_indices: drop_nan(df, input_features, output_features, log=(gap_fill_log_file, trial_key), phase_frame_indices=phase_frame_indices)
    
    def __init__(self, output_channels, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self._built = False
        self.window_size = None
        self.name = "LSTM"
        self.output_window_size = -1
        self.device = device
        self.dropout = dropout
        self.from_hyperparams(**({"output_channels": output_channels} | kwargs))

class TCNPointingRecognition(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "window_size", "predicted_frames", "channel_base", "kernel_size", "depth", "dilation_base", "dilation_base", "output_channels", "residual_blocks", "one_by_one_conv"])
    
    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate):
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]), 
            ("window_size", lambda hp: stats.randint(30//sample_rate, np.min([150//sample_rate, expected_trial_length//sample_rate])).rvs()), # pick between 0.5 - 3s for window size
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
            if k in TCNPointingRecognition._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_channels":
                        # TODO: Double check the weights used
                        if v == 1:
                            self.__dict__["_loss_func"] = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array([7], dtype=np.float32), device='cuda'))
                        else:
                            self.__dict__["_loss_func"] = torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array([0.4717283951, 1, 1.2], dtype=np.float32), device='cuda')) 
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
        
        decoder1 = nn.Linear(layer_out*self._window_size, layer_out, device=self.device)
        nn.init.xavier_uniform_(decoder1.weight)
        nn.init.zeros_(decoder1.bias)
        decoder2 = nn.Linear(layer_out, self._output_channels*self._predicted_frames, device=self.device)
        nn.init.xavier_uniform_(decoder2.weight)
        nn.init.zeros_(decoder2.bias)

        self.decoder = nn.Sequential(nn.Flatten(), decoder1, decoder2, nn.Unflatten(1, (self._predicted_frames, self._output_channels)))
        self.network = nn.Sequential(*layers)
        self._built = True

    def __init__(self, output_channels, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self._built = False
        self.name = "TCN"
        self.device = device
        self.dropout = dropout
        self.from_hyperparams(**({"output_channels": output_channels} | kwargs))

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

def old_train_one_epoch(epoch_index, loss_fn, training_loader, optimizer, model, checkpoint_dir, padded_data=False):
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

        cm = {
            "ACTUAL": [],
            "PREDICTION": []
        }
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
                
                cm["ACTUAL"].extend(vlabels_list)
                cm["PREDICTION"].extend(voutputs_list)
        
        avg_vloss = running_vloss / (i + 1)
        print(f'    | LOSS - training: {avg_loss:.6f}, validation: {avg_vloss:.6f}')
        
        if checkpoint_dir is not None:
            with open(join(checkpoint_dir, f'VLoss.csv'), 'a') as validation_logs:
                validation_logs.write(f"E{epoch_number},{avg_vloss:.6f}\n")

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            if plot_dir is not None:
                plot_stats({"Overall": cm}, ["NULL", "START", "HOLD"], None, None, plot_dir, epoch_number)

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
            if epsilon is not None and loss_diff < epsilon:
                print(f"    | Early Exit, None of the last {patience} runs have improved on the best loss by more than {epsilon} (Max: {max_loss:.4f}, Min: {min_loss:.4f}, Diff: {loss_diff}).")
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

def hyperparam_grid_search(model_arch, batch_size, expected_sequence_length, input_feature_lists, input_features, output_features, dataset_args, checkpoint_dir, nan_strategy, cache: OrderedDict, epsilon=5e-3, patience=5):
    # ensure meta-param gridsearch is consistent between runs if using randomly sampled data
    prng = np.random.RandomState(314159)
    model_tuning_dir = join(checkpoint_dir, "Tuning")
    if not isdir(model_tuning_dir):
        mkdir(model_tuning_dir)
    feature_processing_log_file = join(model_tuning_dir, "trial_extraction_logs.tsv")
    gap_filling_log_file = join(model_tuning_dir, "gap_filling_logs.tsv")
    dataset_parameter_keys = set(["input_features", "window_size", "predicted_frames"])

    def get_feature_subsets(input_features, subset_lengths, samples):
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
        for enumeration_idx, hp in enumerate(grid[last_grid_idx:]):
            # try:
                hpg_idx = enumeration_idx + last_grid_idx
                hp = hp | default_hyperparams
                if "predict_last_frame" in hp and hp["predict_last_frame"]:
                    hp["predicted_frames"] = 1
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
                        sample_rate=resample
                    )
                    print(f"    | Building Dataset with new parameters.")
                    with Progress() as p_bar:
                        dataset = dataset.build(progress_bar=p_bar)
                else:
                    print(f"    | Reusing dataset as no relevant parameters adjusted.")
                previous_hp = {**hp}

                # grab half the dataset, ensuring we keep trials which belong to important / undersampled gestures, then perform leave p out cross validation (creating folds of train-validate data wherein a subset of participants and targets are omitted).
                
                print(f"    | Splitting Dataset for 2-Fold Cross Validation.")
                fold_count = 2
                cv_folds = dataset.train_test_split(
                    0.8,
                     [
                        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1],
                        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][0],
                        # lambda a: "TRUE" if a[PointingDatasetBuilder.DOMINANT_HAND] == a[PointingDatasetBuilder.POINTING_HAND] else "FALSE"
                    ],
                    fold_count,
                    (0.4, lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1] != "OUTSTRETCHED" and a[PointingDatasetBuilder.BEHAVIOUR_INFO][0] != "OCCLUDED")
                )

                cv_loss = []
                for i, (train_indices, validate_indices) in enumerate(cv_folds):
                    print(f"    |\n    | K-Fold Cross Validation - Fold {i+1} / {fold_count} (T:{train_indices.shape[0]}, V:{validate_indices.shape[0]})")

                    model = make_model(hp)
                    optimiser = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
                    train_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))
                    validate_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(validate_indices))

                    v_loss, _ = train_model(model, (train_dataset, validate_dataset), loss, optimiser, None, padding, epoch_count, epsilon = epsilon, patience=patience)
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
                    classes = ["NULL", "START", "HOLD"]
                    
                    with torch.no_grad(), Progress() as p_bar:
                        t_task = p_bar.add_task(f"  | Evaluating Model on Testing Data.", total=len(validate_dataset))

                        for i, tdata in enumerate(validate_dataset):
                            # get input and labels
                            tinputs, tlabels, tseq_lengths, annotations = tdata
                            tinputs = tinputs.to("cuda:0")
                            tlabels = tlabels.to("cuda:0")

                            # execute model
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

                            # group model predicitions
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

                            p_bar.advance(t_task)
                        plot_stats({"Outstretched": outstretched_eval, "Proximal": proximal_eval, "HipFire": hipfire_eval, "Overall": cm}, classes, None, None, model_tuning_dir, grid_name)
                    hyperparams = { k: v for k, v in hp.items() }
                    feature_file = join(checkpoint_dir, f"{grid_name}.json")
                    with open(feature_file, 'w') as hpf:
                        json.dump(hyperparams, hpf)
            # except Exception as e:
            #     print(f"    | Failed to process current hyperparameters due to {e}")
        return hyperparams, optimal_model

    # meta_params
    epoch_count = 10
    default_hyperparams = {}
    
    if "POINTING_PHASE" in output_features:
        # loss weighted based on distribution of frames for each pointing phase (majority of data is NULL phase)
        loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array([0.4717283951, 1, 1.2], dtype=np.float32), device='cuda'))
        default_hyperparams["output_channels"] = 3
    else:
        # loss weighted based on distribution of frames for pointing vs non-pointing (majority of data is NULL and START phase)
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array([7], dtype=np.float32), device='cuda'))
        default_hyperparams["output_channels"] = len(output_features)
    
    if model_arch == "LSTM":
        ## LSTM
        hyperparam_grid = {
            # parameter - ((sample_ranges), num_samples)
            "input_features": [],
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
            "input_features": [],
            "window_size": sorted(prng.choice(np.arange((50 // dataset_args.resample) if dataset_args.resample is not None else 100, (450 / dataset_args.resample) // 2 if dataset_args.resample is not None else 225, dtype=int), size=16, replace=False).tolist(), reverse=True),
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
    feature_lists_file = join(checkpoint_dir, "feature_lists.json")
    hyperparams_file = join(checkpoint_dir, "hyperparams.json")
    hpg_file = join(checkpoint_dir, "hyperparam_grid.json")
    fg_log_file = join(checkpoint_dir, "features_grid.log")
    flg_log_file = join(checkpoint_dir, "feature_lists_grid.log")
    
    if isfile(hpg_file):
        hyperparam_grid = {}
        with open(hpg_file, 'r') as hpg_json:
            hyperparam_grid = json.load(hpg_json)
    else:
        with open(hpg_file, 'w') as hpg_json:
            json.dump(hyperparam_grid, hpg_json, cls=json_serialize)

    # We first want to identify which subset of features is best (e.g. joints only, jointless, finger-less, all data)
    if len(input_feature_lists) > 0:
        print(f"  | Multiple Feature Lists Provided: {len(input_feature_lists)}, with lengths: {[len(i) for i in input_feature_lists]}")
        if isfile(flg_log_file):
            flg_logs = pd.read_csv(flg_log_file, index_col=0, names=["vloss"])["vloss"].values
            best_validation_loss = np.nanmin(flg_logs)
            last_grid_idx = flg_logs.shape[0]
            if isfile(feature_lists_file):
                with open(feature_lists_file) as f_file:
                    input_features = json.load(f_file)["input_features"]
        feature_list_grid = [dict(zip(hyperparam_grid.keys(), v)) for v in product(input_feature_lists, *[[v[-1]] for k, v in hyperparam_grid.items() if k != "input_features"])]
        print(f"  | Performing Feature List Selection (n={len(input_feature_lists)}, starting from idx: {last_grid_idx})")
        if last_grid_idx < len(input_feature_lists):
            oif, _ = search_grid(feature_list_grid, last_grid_idx, best_validation_loss, default_hyperparams, "feature_lists")
            if oif is not None:
                input_features = oif["input_features"]
        
    feature_size = len(input_features)
    input_feature_grid = get_feature_subsets(
        input_features, 
        [feature_size, *prng.choice(np.arange(feature_size//2, feature_size-2), size=6, replace=False).tolist()], 
        4
    )

    last_grid_idx=0
    # We want to process the input features first with the simplest model before proceeding to refine a more complicated model.
    if isfile(fg_log_file):
        fg_logs = pd.read_csv(fg_log_file, index_col=0, names=["vloss"])["vloss"].values
        best_validation_loss = np.nanmin(fg_logs)
        last_grid_idx = fg_logs.shape[0]
        if isfile(features_file):
            with open(features_file) as f_file:
                optimal_input_features = json.load(f_file)["input_features"]

    feature_grid = [dict(zip(hyperparam_grid.keys(), v)) for v in product(input_feature_grid, *[[v[-1]] for k, v in hyperparam_grid.items() if k != "input_features"])]
    print(f"  | Performing Feature Optimisation (n={len(feature_grid)}, starting from idx: {last_grid_idx})")
    if last_grid_idx < len(feature_grid):
        oif, _ = search_grid(feature_grid, last_grid_idx, best_validation_loss, default_hyperparams, "features")
        if oif is not None:
            optimal_input_features = oif["input_features"]

    if isfile(hyperparams_file):
        with open(hyperparams_file, 'r') as f_file:
            processed_parameters = json.load(f_file)
        print(f"  | Previous Processed Parameters Loaded: {processed_parameters}")
    else:
        processed_parameters = { "input_features": optimal_input_features } | default_hyperparams
        with open(hyperparams_file, 'w') as f_file:
            json.dump(processed_parameters, f_file)

    last_grid_idx=0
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
            processed_parameters[parameter_key] = current_parameter[0]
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

def plot_stats(cms, classes, tloss, vloss, output_dir, idx=None):
    ## Plotting confusion matrix
    fig, axes = plt.subplots(ncols=len(cms), figsize=(16,9))
    fig.suptitle("Behaviour Confusion Matrices")
    
    for i, k in enumerate(cms.keys()):
        if type(axes) is np.ndarray:
            ax = axes[i]
            ax.set_title(k)
        else: 
            ax = axes
            ax.set_title("Overall")

        predicitions_present = len(cms[k]["ACTUAL"]) > 0 and len(cms[k]["PREDICTION"]) > 0
        if predicitions_present:
            conf_mat = confusion_matrix(cms[k]["ACTUAL"], cms[k]["PREDICTION"])
            conf_mat = ConfusionMatrixDisplay(conf_mat, display_labels=classes)
        
            conf_mat.plot(ax=ax)
        else:
            ax.text(0, 0, "N/A")


    fig.savefig(join(output_dir, f"ConfusionMatrix{'' if idx is None else f'-{idx}'}.png"))
    plt.close(fig)

    if tloss is None or vloss is None:
        return
    
    fig, axes = plt.subplots(ncols=2, figsize=(32,9))
    fig.suptitle("Training Loss")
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
    axes[0].plot(tloss["Label"].values, tloss["Loss"].values)
    axes[0].set_title(f"Training loss per 100 batches (n={batch_count} per epoch)")
    axes[0].set_xlabel("Batch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(vloss["Epoch"].values, vloss["Loss"])
    axes[1].set_title("Validation loss per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    fig.savefig(join(output_dir, f"Losses{'' if idx is None else f'-{idx}'}.png"))
    plt.close(fig)

def process_args():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("-d", "--training_data_dir",        type=Path,              help="Path to directory containing training data.")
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
    parser.add_argument("--resume",                                                 help="Pick-up from last run model",                     default=False, action='store_const', const=True)
    parser.add_argument("--checkpoint",                     type=Path, nargs="?",   help="Pick-up from a specific checkpoint",              default=None),
    parser.add_argument("--eval_only",                                              help="Load model provided with --checkpoint without continuing training and evaluate it.", default=False, action='store_const', const=True)
    args = parser.parse_args()

    checkpoint_dir = None
    checkpoint_path = None
    if args.checkpoint:
        print(f"Checkpoint Provided: {args.checkpoint}")
        if args.checkpoint.name.endswith(".pt"):
            checkpoint_path = args.checkpoint
            checkpoint_dir = dirname(checkpoint_path)
        else:
            checkpoint_dir = args.checkpoint
    elif args.resume:
        last_trained_model_dir = sorted(listdir(args.export_dir), reverse=True)
        if len(last_trained_model_dir) < 1:
            print(f"Unable to locate any models in the provide export_dir: {args.export_dir}")
            parser.print_help()
            exit()
        checkpoint_dir = join(args.export_dir, last_trained_model_dir[0])
        print(f"Resuming training for: {checkpoint_dir}")

        checkpoint_path = sorted([d for d in listdir(checkpoint_dir) if d.endswith(".pt")], key=lambda f: int(f[7:-3]), reverse=True)
        if len(checkpoint_path) < 1:
            checkpoint_path = None
        else:
            checkpoint_path = join(checkpoint_dir, checkpoint_path[0])
            print(f"Prior checkpoint exists: {checkpoint_path}")

    # if empty_model_dir:
    #     rmdir(empty_model_dir)

    hyperparams = None

    if checkpoint_dir is not None:
        args_file = join(checkpoint_dir, "args.txt")
        args = parser.parse_args([f'@{args_file}'])
        hyperparam_file = join(checkpoint_dir, "hyperparams.json")
        if isfile(hyperparam_file):
            with open(hyperparam_file, 'r') as hpf:
                hyperparams = json.load(hpf)
                print(f"Loaded current best hyperparameters from: {hyperparam_file}\n{hyperparams}")

    architecture = "LSTM" if args.lstm or not args.tcn else "TCN"

    input_feature_lists = []
    input_features = []
    if args.input_features:
        if isfile(args.input_features):
            with open(args.input_features, 'r') as input_features_file:
                for line in input_features_file:
                    input_features.append(line.rstrip("\n"))
        elif isdir(args.input_features):
            input_feature_list_files = [
                join(args.input_features, input_feature_file) for input_feature_file in listdir(args.input_features) if input_feature_file.endswith("input.txt") and isfile(join(args.input_features, input_feature_file))
            ]
            print(f"Provided directory of feature lists, loading the following {len(input_feature_list_files)} files: {input_feature_list_files}")
            for ifl in input_feature_list_files:
                input_features = []
                with open(ifl, 'r') as input_features_file:
                    for line in input_features_file:
                        if architecture == "LSTM" or (line not in ["Frame", "Time"]):
                            input_features.append(line.rstrip("\n"))
                input_feature_lists.append(input_features.copy())
    else:
        print(f"Unable to locate input features file at: {args.input_features}")

    output_features = []
    if args.output_features and isfile(args.output_features):
            with open(args.output_features, 'r') as output_features_file:
                for line in output_features_file:
                        output_features.append(line.rstrip("\n"))
    else:
        print(f"Unable to locate output features file at: {args.output_features}")

    if hyperparams is None:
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

    expected_sequence_length = 450 // args.resample if args.resample else 450
    if checkpoint_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_dir = join(args.export_dir, f'{timestamp}-{architecture}-Detection')
        mkdir(checkpoint_dir)
        with open(join(checkpoint_dir, "args.txt"), "w") as args_file:
            args_file.write('\n'.join(sys.argv[1:]))

    return checkpoint_dir, args.resample, architecture, expected_sequence_length, input_feature_lists, input_features, output_features, hyperparams, args.eval_only, checkpoint_path, args

def main(checkpoint_dir, resample, architecture, expected_sequence_length, input_feature_lists, input_features, output_features, hyperparams, skip_training, checkpoint_path, args):
    print(f"{basename(checkpoint_dir)} (PID: {getpid()}) - {torch.cuda.is_available()}")

    trial_extraction_log_file = join(checkpoint_dir, "trial_extraction_logs.tsv")
    gap_fill_log_file = join(checkpoint_dir, "gap_fill_logs.tsv")

    data_cache = OrderedDict()

    model = None
    if not skip_training and checkpoint_path is None:
        hyperparams, model = hyperparam_grid_search(architecture, args.batch_size, expected_sequence_length, input_feature_lists, input_features, output_features, args, checkpoint_dir, architecture, cache=data_cache, patience=3 if architecture == "TCN" else 5)
        print("  | Finished Hyper-param search.")

    print(f"  | Using {len(hyperparams['input_features'])} input features")

    match architecture:
        case "LSTM":
            predicted_frames = -1
            if model is None:
                model = LSTMPointingRecognition(len(hyperparams["input_features"]), hyperparams["output_channels"], 'cuda', hyperparams["hidden_size"], hyperparams["lstm_layers"], hyperparams["fcn_layers"], hyperparams["fcn_width"])
            padding = True
            nan_strategy = lambda df, trial_key: drop_nan(df, hyperparams["input_features"], output_features, log=(gap_fill_log_file, trial_key))
        case "TCN":
            predicted_frames = hyperparams.get("predicted_frames", hyperparams.get("window_size", -1))
            if model is None:
                model = TCNPointingRecognition(len(hyperparams["input_features"]), hyperparams["channel_base"], hyperparams["output_channels"], hyperparams["window_size"], predicted_frames, hyperparams["depth"], hyperparams["kernel_size"], "cuda", dilation_base=hyperparams["dilation_base"], residual_blocks=hyperparams["residual_blocks"], one_by_one_conv=hyperparams["one_by_one_conv"])
            padding = False
            nan_strategy = lambda df, trial_key: fill_nan(df, hyperparams["input_features"], output_features, log=(gap_fill_log_file, trial_key))
    
    # dataset construction (dataframes are loaded lazily (only when needed) and cached (can limit number loaded, exchanging mem usage for CPU))
    resample = resample if resample else 1
    dataset_builder = PointingDatasetBuilder(
        args.training_data_dir,
        data_cache,
        nan_strategy,
        lambda df, trial_key: get_features(df, hyperparams["input_features"], output_features, expected_sequence_length if architecture == "LSTM" else None, log=(trial_extraction_log_file, trial_key)), 
        predicted_frames, 
        hyperparams.get("window_size", -1), 
        args.cache_limit,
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

    train_validate_indices_gen, test_indices = dataset.train_validate_test_split(0.8, 0.8, [
        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1],
        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][0],
        # lambda a: "TRUE" if a[PointingDatasetBuilder.DOMINANT_HAND] == a[PointingDatasetBuilder.POINTING_HAND] else "FALSE"
    ], folds = 1)
    train_indices, validation_indices = next(train_validate_indices_gen)
    train_loader = DataLoader(dataset, args.batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))# [0:50]))
    validation_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(validation_indices))# [0:50]))
    test_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(test_indices))#[0:50]))

    print("  | {0} Model created with following HyperParams:\n{1}".format(architecture, '\n  |   '.join([f'{k}: {v}' for k, v in hyperparams.items()])))
    # summary(model, (expected_sequence_length, len(hyperparams["input_features"])))

    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

    if hyperparams["output_channels"] == 1:
        # loss weighted based on distribution of frames for pointing vs non-pointing (majority of data is NULL and START phase)
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array([7], dtype=np.float32), device='cuda'))
    else:
        # loss weighted based on distribution of frames for each pointing phase (majority of data is NULL phase)
        loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array([0.4717283951, 1, 1.2], dtype=np.float32), device='cuda'))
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

    classes = ["NULL", "START", "HOLD"]
    batch_losses = pd.read_csv(join(output_dir, "TLoss.csv"), names=["Epoch", "Batch", "Loss"])
    validation_losses = pd.read_csv(join(output_dir, "VLoss.csv"), names=["Epoch", "Loss"])
    plot_stats({"Outstretched": outstretched_eval, "Proximal": proximal_eval, "HipFire": hipfire_eval}, classes, batch_losses, validation_losses, output_dir, "by_getsure")
    plot_stats({"Overall": cm}, classes, None, None, output_dir, "overall")

if __name__ == '__main__':
    checkpoint_dir, resample, architecture, expected_sequence_length, input_feature_lists, input_features, output_features, hyperparams, skip_training, checkpoint_path, args = process_args()
    try:
        main(checkpoint_dir, resample, architecture, expected_sequence_length, input_feature_lists, input_features, output_features, hyperparams, skip_training, checkpoint_path, args)
    except Exception as pkmn_ex:
        trace_file = join(checkpoint_dir, "err.log")
        print(f"Unexpected error encountered. Writing trace to: {trace_file}")
        tb = traceback.format_exception(pkmn_ex)
        with open(trace_file, 'a') as err_file:
            err_file.writelines(tb)
            err_file.write("\n")
        print('\n'.join(tb))