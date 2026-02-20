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
from ml.common.core_model_training import load_input_features, load_output_features, pad, save_logs, fill_nan, drop_nan, negative_log_likelihood_loss, halving_random_parameter_search, train_model, TCNBlockLayer, unpack_batch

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
    _ALLOWED_KEYS = set(["input_features", "input_size", "hidden_size", "lstm_layers", "fcn_layers", "fcn_width", "output_channels", "output_class_sizes"])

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
    
    def calc_loss(self, labels, predictions, sequence_lengths, annotations, reporting_func=None):
        unpacked_labels, unpacked_predictions = unpack_batch(labels, predictions, sequence_lengths)

        if len(self._output_class_sizes) > 1:
            split_outputs = []
            output_start = 0
            for class_size in self._output_class_sizes:
                output_group = unpacked_predictions[..., output_start:output_start+class_size]
                output_start += class_size
                split_outputs.append(torch.argmax(output_group, dim=1))
            unpacked_predictions = torch.stack(split_outputs, dim=-1)
        else:
            unpacked_predictions = torch.argmax(unpacked_predictions, dim=-1)

        # With the batchless data, calculate the loss.
        loss = self._loss_func(unpacked_labels, unpacked_predictions)

        # If the reporting function is given, call it with the label, prediction, and annotations (should be already unbatched)
        if reporting_func is not None:
            reporting_func(labels.to("cpu").numpy().list(), predictions.to("cpu").numpy().list(), annotations)

        return loss
    
    def from_hyperparams(self, **hyperparams):
        self._built = False
        invalid_params = []
        for k, v in hyperparams.items():
            if k in LSTMPointingRecognition._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_class_sizes":
                        # TODO: Double check the weights used
                        loss_funcs = []
                        for class_count, class_weights in v:
                            if class_count == 2:
                                loss_funcs.append(torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array(class_weights, dtype=np.float32), device='cuda')))
                            else:
                                loss_funcs.append(torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array(class_weights, dtype=np.float32), device='cuda')))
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
        return lambda df, trial_key, phase_frame_indices: drop_nan(df, input_features, output_features, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)
    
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
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)

    @property
    def packed(self):
        return False
    
    @property
    def built(self):
        return self._built
    
    def calc_loss(self, labels, predictions):
        return self._loss_func(labels, predictions)

    # given the labels and model predictions, unbatch the data 
    def calc_unbatched_loss(self, labels, predictions):
        return self._loss_func(labels, predictions)
    
    def from_hyperparams(self, **hyperparams):    
        self._built = False
        invalid_params = []
        for k, v in hyperparams.items():
            if k in TCNPointingRecognition._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_channels":
                        # TODO: Double check the weights used, need to adjust based on the output channels (e.g. need 2d if predicting 2 phases)
                        if v == 1:
                            self.__dict__["_loss_func"] = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array([7, 7], dtype=np.float32), device='cuda'))
                        else:
                            self.__dict__["_loss_func"] = torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array([0.4717283951, 1, 1.2, 0.4717283951, 1, 1.2], dtype=np.float32), device='cuda'))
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

# How to extract features and labels from the data
def get_features(dataframe, in_features, out_features, expected_sequence_length, predicted_frames = -1, log=None):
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
        input_frame = pad(input_frame, expected_sequence_length, tailing=predicted_frames<1)
        output_frame = pad(output_frame, expected_sequence_length, tailing=predicted_frames<1)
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

    return (input_frame.loc[:, in_features].astype('float32').values, output_frame.astype('float32').values, sequence_length)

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

def old_train_model(model: nn.Module, datasets, loss_fn, optimizer, checkpoint_dir, padding, epoch_count = 50, last_checkpoint_path = None, plot_dir = None, epsilon = None, patience = 20):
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

def old_main(checkpoint_dir, resample, architecture, expected_sequence_length, input_feature_lists, input_features, output_features, hyperparams, skip_training, checkpoint_path, args):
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


### Program Setup and Start
def main(checkpoint_dir, sample_rate, architecture, expected_trial_length, input_feature_lists, output_feature_list, skip_training, checkpoint_path, args):
    print(f"{basename(checkpoint_dir)} (PID: {getpid()}) - {torch.cuda.is_available()}")
    
    # scipy.stats.rand

    trial_extraction_log_file = join(checkpoint_dir if checkpoint_path is None else dirname(checkpoint_path), "trial_extraction_logs.tsv")
    gap_fill_log_file = join(checkpoint_dir if checkpoint_path is None else dirname(checkpoint_path), "gap_fill_logs.tsv")
    dataset_builder_logfile = join(checkpoint_dir if checkpoint_path is None else dirname(checkpoint_path), "dataset_builder_logs.tsv")

    trials = PointingDatasetBuilder.__fetchtrials__(args.training_data_dir, exclude = lambda _, trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT")
    # print(trials)
    model = None
    output_features = [x[0] for x in output_feature_list]
    output_class_sizes = [(x[1], x[2]) for x in output_feature_list]
    match architecture:
        case "LSTM":
            model = LSTMPointingRecognition(output_class_sizes)
        case "TCN":
            model = TCNPointingRecognition(output_class_sizes)
    
    # Perform parameter tuning, or load last hyper_params.
    hyperparams = halving_random_parameter_search(model, args.training_data_dir, input_feature_lists, output_features, expected_trial_length, sample_rate, checkpoint_dir, args.cache_limit, False, get_features, trials, args.batch_size, args.halving_rounds, args.halving_ratio, args.halving_epochs, args.halving_factor)
    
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
        dataset = dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)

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
    ])

    train_loader = DataLoader(dataset, args.batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))
    validation_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(validation_indices))
    test_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(test_indices))

    print("  | {0} Model created with following HyperParams:\n{1}".format(architecture, '\n  |   '.join([f'{k}: {v if k != "input_features" else len(v)}' for k, v in hyperparams.items()])))
    # summary(model, (expected_sequence_length, len(hyperparams["input_features"])))

    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

    optimiser = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.5)

    epoch_count = 100

    if not skip_training:
        _, output_dir = train_model(model, (train_loader, validation_loader), optimiser, checkpoint_dir, epoch_count = epoch_count, last_checkpoint_path = checkpoint_path, plot_dir = checkpoint_dir, classification=True)
    else:
        output_dir = dirname(checkpoint_path)
        print("  | Skipping model training")

    # hipfire_eval = {
    #     "PREDICTION": [],
    #     "ACTUAL": []
    # }
    # proximal_eval = {
    #     "PREDICTION": [],
    #     "ACTUAL": []
    # }
    # outstretched_eval = {
    #     "PREDICTION": [],
    #     "ACTUAL": []
    # }
    
    # cm = {
    #     "PREDICTION": [],
    #     "ACTUAL": []
    # }

    model.eval()
    average_test_loss = 1_000_000
    running_tloss = 0
    with torch.no_grad(), Progress() as p_bar:
        t_task = p_bar.add_task(f"  | Evaluating Model on Testing Data.", total=len(test_loader))

        for i, tdata in enumerate(test_loader):
            tinputs, tlabels, tseq_lengths, annotations, dropped = tdata
            if len(dropped) > 0:
                    print(f"The following trials were dropped from the batch, check logs for cause - {dropped}")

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
            else:
                tlabels = tlabels.view(-1)
                toutputs = toutputs.view(-1, toutputs.size(-1))
            tloss = model.calc_loss(toutputs, tlabels)
            running_tloss += tloss

            running_tloss += tloss
            p_bar.advance(t_task, advance=1)

    average_test_loss = running_tloss / (i+1)
    print(f"    | Loss - test: {average_test_loss:.6f}")

    batch_losses = pd.read_csv(join(output_dir, "TLoss.csv"), names=["Epoch", "Batch", "Loss"])
    validation_losses = pd.read_csv(join(output_dir, "VLoss.csv"), names=["Epoch", "Loss"])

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

    architecture = "LSTM" if args.lstm or not args.tcn else "TCN"
    expected_trial_length = 450

    if checkpoint_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_dir = join(args.export_dir, f'{timestamp}-{architecture}-Recognition')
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