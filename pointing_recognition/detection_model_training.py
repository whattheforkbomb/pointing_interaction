## Util
import sys
import argparse
import datetime
from rich.progress import Progress
from datetime import datetime
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt

## Data
from os.path import isfile, isdir, join, dirname, basename
from os import getpid, mkdir, listdir, rmdir
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import product
from pointing_dataset import PointingDataset, PointingDatasetBuilder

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

# TODO:
# - define the different models we want to train for both detection of pointing gestures and for prediction of pointing direction.
# - We want to look at training LSTM and TCN models (using sliding windows with between 20-50% overlap)
# - We want to train the models individually, using arguments to specify which model we want to train (such that script can be run in parallel on cloud machine)
# - Each trial contains 300-450 frames of data, which have the output values/classes labelled in a subset of frames, such that the predicted value is NULL/NaN if there is nothing to detect, or a class or value if there is something to predict (names of columns to be determined)
# - Data should be split into 80/20 training / test subsets, with the training set further split into 80/20 training / validation subsets.
#   - Training should explore k-fold cross validation, as

class LSTMPointingClassifier(nn.Module):
   def __init__(self, input_size, num_classes, hidden_size, num_layers, device, dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.name = "LSTM"
        
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            # num_layers=num_layers).double()
                            num_layers=num_layers, batch_first=True, device=device, bidirectional=False, dropout=dropout)
        
        self.fc = nn.Sequential(nn.Linear(hidden_size, num_classes*5, device=device), nn.Linear(num_classes*5, num_classes, device=device))
        # self.fc = nn.Linear(hidden_size, num_classes, device=device)

   def forward(self, x, seq_lengths=None):
        # h_0 = Variable(torch.zeros(
        #     (self.num_layers, x.size(0), self.hidden_size), dtype=np.float64))
        
        # c_0 = Variable(torch.zeros(
        #     (self.num_layers, x.size(0), self.hidden_size), dtype=np.float64))
        
        # Propagate input through LSTM
        # print(x.shape)
        if seq_lengths is not None:
            # seq_lengths = LongTensor(zip(list(map(len, inputs)), [len(inputs[0][0]) for x in range(len(inputs))]))
            seq_lengths, perm_idx = seq_lengths.sort(0, descending=True)
            x = x[perm_idx]
            packed_in = pack_padded_sequence(x, seq_lengths.cpu(), batch_first=True, enforce_sorted=False)
            # print(x.shape)
        else:
            packed_in = x

        packed_out, (h_out, c_out) = self.lstm(packed_in)#, (h_0, c_0))
        
        if seq_lengths is not None:
            padded_out, input_sizes = pad_packed_sequence(packed_out, batch_first=True)
            # if padded_out.shape != x.shape:
            #     print("Failed to unpack sequence into padded data...", packed_out.data.shape, padded_out.shape, x.shape)
        else:
            padded_out = packed_out
        # print(padded_out.shape)
        # h_out = h_out.view(-1, self.hidden_siz
        out = self.fc(padded_out)
        # print(out.shape)
        return out

# derived from https://www.kaggle.com/code/ceshine/pytorch-temporal-convolutional-networks
class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout = 0.3, device='cpu'):
        super().__init__()
        self.pad = torch.nn.ZeroPad2d((padding, 0, 0, 0))
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size), stride=stride, padding=0, dilation=dilation, device=device)
        self.conv2 = nn.Conv2d(out_channels, out_channels, (1, kernel_size), stride=stride, padding=0, dilation=dilation, device=device)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.net = nn.Sequential(self.pad, self.conv1, self.relu, self.dropout, self.pad, self.conv2, self.relu, self.dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1, device=device) if in_channels != out_channels else None

    def forward(self, x):
        out = (self.net(x).unsqueeze(2)).squeeze(2)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCNPointingClassifier(nn.Module):
    def __init__(self, num_channels, kernel_size, dropout, device):
        super().__init__()
        self.name = "TCN"
        layers = []
        num_levels = len(num_channels)-1
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_channels[i]
            out_channels = num_channels[i+1]
            layers += [TCNBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]
        
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Linear(num_channels[-1], 1, device=device)
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        print(f"Data passed into TCN{x.shape}")
        return self.decoder(self.dropout(self.network(x)[:, :, -1]))

def train_one_epoch(epoch_index, loss_fn, training_loader, optimizer, model, checkpoint_dir, padded_data = False):
    def track_loss(running_loss, frequency):
        last_loss = running_loss / frequency # average loss per batch
        print(f'    | batch {i+1} loss: {last_loss:.6f}')
        return last_loss

    running_loss = 0.
    last_loss = 0.

    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    length = len(training_loader)
    print(f"    | Batches within epoch: {length}")
    loss_output_frequency = 100
    with Progress() as p_bar:
        c_task = p_bar.add_task(f"    | Training Epoch {epoch_index}", total=length)
        for i, data in enumerate(training_loader):
            # Every data instance is an input + label pair
            inputs, labels, seq_lengths, _ = data
            # print(seq_lengths.shape)
            inputs = inputs.to("cuda:0")
            labels = labels.to("cuda:0")
            # print(f"inputs nan: {torch.isnan(inputs).any()}, {torch.isnan(labels).any()}")
            
            # Zero your gradients for every batch!
            optimizer.zero_grad()

            # Make predictions for this batch
            outputs = model(inputs, seq_lengths if padded_data else None)

            # if len(outputs[0][0]) > len(labels[0][0]):
            #     # print(outputs.shape)
            #     print(outputs[0][0])
            #     outputs = torch.argmax(outputs, dim=2, keepdim=True)
            #     print(outputs[0][0])
                # print(outputs.shape)

            # unpack your output if required
            if padded_data:
                # Mask to identify valid (non-padded) values
                mask = torch.arange(outputs.size(1)).expand(len(seq_lengths), outputs.size(1)) < seq_lengths.unsqueeze(1)
                mask = mask.unsqueeze(-1).expand_as(outputs) 
                # Compute the loss only for valid values
                outputs = outputs[mask].view(-1, outputs.size(-1))  # Flatten outputs for loss calculation
                labels = labels[mask[:, :, 0]].view(-1)
                # print(outputs)
                # print(labels)
                # print("Train", outputs.shape, labels.shape, mask.shape)
                # labels = labels.view(-1)  # Flatten targets
                # mask = mask.view(-1)  # Flatten mask

                # outputs = outputs[mask]
                
            # Compute the loss and its gradients
            loss = loss_fn(outputs, labels)
            # loss = F.cross_entropy(outputs, labels)
            # print(loss.shape, loss)
            
            # # We want to ignore any loss derived from the padded frames
            # loss_mask = inputs[:,:,0] != -5
            # # print(loss_mask)
            # loss_masked = loss.where(loss_mask, torch.tensor(0.0))
            # print(loss_masked.shape, loss_masked)
            # loss = loss_masked.sum() / loss_mask.sum()
            # print(loss.shape, loss)
            loss.backward()

            # Adjust learning weights
            optimizer.step()

            # Gather data and report
            running_loss += loss.item()
            # print(outputs.shape, running_loss)
            if i % loss_output_frequency == loss_output_frequency-1:
                last_loss = track_loss(running_loss, loss_output_frequency)
                with open(join(checkpoint_dir, f'TLoss.csv'), 'a') as training_logs:
                    training_logs.write(f"E{epoch_index},{i+1},{last_loss:.6f}\n")
                running_loss = 0.
            
            p_bar.update(c_task, advance=1)

    if i % loss_output_frequency != loss_output_frequency-1:
        last_loss = track_loss(running_loss, (i % loss_output_frequency)+1)
        # with open(join(checkpoint_dir, f'TLoss.csv'), 'a') as training_logs:
        #     training_logs.write(f"E{epoch_index},{i+1},{last_loss:.6f}\n")

    return last_loss

def train_model(model: nn.Module, datasets, loss_fn, optimizer, checkpoint_dir, padding, args, epoch_count = 20, last_checkpoint_path = None):
    first_epoch_num = 0
    if last_checkpoint_path is not None:
        checkpoint_dir = dirname(last_checkpoint_path)
        first_epoch_num = int(basename(last_checkpoint_path)[7:-3]) + 1
        model.load_state_dict(torch.load(last_checkpoint_path, weights_only=True))
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_dir = join(checkpoint_dir, f'{timestamp}-{model.name}')
        mkdir(checkpoint_dir)
        with open(join(checkpoint_dir, "args.txt"), "w") as args_file:
            args_file.write('\n'.join(args[1:]))
    # writer = SummaryWriter('runs/fashion_trainer_{}'.format(timestamp))

    best_vloss = 1_000_000.
    print(f"{model.name} (PID: {getpid()})")
    for epoch_number in range(first_epoch_num, epoch_count):
        print(f'  | EPOCH {epoch_number}/{epoch_count}')

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_number, loss_fn, datasets[0], optimizer, model, checkpoint_dir, padding)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and using population
        # statistics for batch normalization.
        model.eval()

        # Disable gradient computation and reduce memory consumption.
        print(f'    | Validating Epoch {epoch_number}')
        with torch.no_grad():
            for i, vdata in enumerate(datasets[1]):
                vinputs, vlabels, vseq_lengths, _ = vdata
                vinputs = vinputs.to("cuda:0")
                vlabels = vlabels.to("cuda:0")

                voutputs = model(vinputs, vseq_lengths if padding else None)

                if padding:
                    # vmask = torch.arange(voutputs.size(1)).expand(len(vseq_lengths), voutputs.size(1)) < vseq_lengths.unsqueeze(1)
                    # vmask = vmask.unsqueeze(-1).expand_as(voutputs)
                    # # Compute the loss only for valid values
                    voutputs = voutputs.view(-1, voutputs.size(-1))  # Flatten outputs for loss calculation
                    # print(vlabels.shape)
                    vlabels = vlabels[:, :voutputs.size(0), :].view(-1)
                    # print("Validation", vinputs.shape, vlabels.shape, voutputs.shape, vseq_lengths.shape, vseq_lengths[0])
                vloss = loss_fn(voutputs, vlabels)
                running_vloss += vloss
        
        avg_vloss = running_vloss / (i + 1)
        print(f'    | LOSS - training: {avg_loss:.6f}, validation: {avg_vloss:.6f}')

        # Log the running loss averaged per batch
        # for both training and validation
        # writer.add_scalars('Training vs. Validation Loss',
        #                 { 'Training' : avg_loss, 'Validation' : avg_vloss },
        #                 epoch_number + 1)
        # writer.flush()
        with open(join(checkpoint_dir, f'VLoss.csv'), 'a') as validation_logs:
            validation_logs.write(f"E{epoch_number},{avg_vloss:.6f}\n")

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = f'model-V{epoch_number}.pt'
            torch.save(model.state_dict(), join(checkpoint_dir, model_path))
    return checkpoint_dir

# How to extract features and labels from the data
def get_features(dataframe, in_features, out_features, nan_strategy = "SKIP", expected_sequence_length = None):
    shape_logs = []
    def pad(df, axis=0, columns=None):
        padding = np.zeros((expected_sequence_length-df.shape[0] if axis == 0 else df.shape[0], df.shape[1] if columns is None else len(columns)))
        padding.fill(2)
        if axis == 0:
            padding = pd.DataFrame(padding, columns=df.columns.copy())
        else:
            padding = pd.DataFrame(padding, columns=columns, index=df.index.copy())
        padded = pd.concat([df, padding], ignore_index=False, axis=axis)
        shape_logs.append(f"Padding sequence. expected_sequence_length={df.shape}, axis={axis}, columns={columns}, padding={padding.shape}")
        return padded
    
    filtered_dataframe = dataframe

    shape_logs.append(f"Original dataframe shape {filtered_dataframe.shape}")
    features_in_dataset = [f for f in in_features if f in filtered_dataframe]

    # How to deal with frames containing NaN values:
    if "SKIP" in nan_strategy: 
        # Skip the frames with NaN data
        filtered_dataframe = filtered_dataframe.loc[~filtered_dataframe[features_in_dataset].isnull().any(axis=1), :]
    elif "FORWARD_FILL" == nan_strategy:
        # Fill the missing frames with the previous valid value. TODO: How to resolve if no valid value from the beginning, backfill?
        pass

    shape_logs.append(f"dataframe shape post nan frame removal {filtered_dataframe.shape}")

    # If we are batching we want data to be padded to the same length, e.g. all sequences in the batch must have the same length
    sequence_length = filtered_dataframe.shape[0]
    if expected_sequence_length is not None and filtered_dataframe.shape[0] < expected_sequence_length:
        filtered_dataframe = pad(filtered_dataframe)
        shape_logs.append(f"Previous unpadded length: {dataframe.shape}, post-padding length: {filtered_dataframe.shape}")
    
    # print("dataframe shape after padding", filtered_dataframe.shape)

    # TODO: Make sure to record any cases where data is gap-filled or removed...
    missing_features = list(set(in_features) - set(features_in_dataset))
    input_frame = filtered_dataframe.loc[:, features_in_dataset]
    shape_logs.append(f"Input dataframe shape {input_frame.shape}")

    if len(missing_features) > 0:
        print("Padding missing columns", missing_features)
        input_frame = pad(input_frame, 1, missing_features)
        # print("Missing columns padded", input_frame.columns)    
        shape_logs.append(f"Input dataframe shape post column padding {input_frame.shape}")

    float64_cols = list(input_frame.select_dtypes(include='float64'))
    if len(float64_cols) > 0:
        input_frame[float64_cols] = input_frame.loc[:, float64_cols].astype('float32')

    shape_logs.append(f"input frame shape post float64 => float32 conversion {input_frame.shape}")

    if "POINTING_PHASE" in out_features:
        phase = filtered_dataframe.loc[:, "POINTING_PHASE"].values
        shape_logs.append(f"output length prior to dataframe {phase.shape}")
        # encoded_phase = np.zeros((filtered_dataframe.shape[0], 3))
        # encoded_phase[(phase[:] != "HOLD_PHASE") & (phase[:] != "START_PHASE"), 0] = True
        # encoded_phase[(phase[:] == "START_PHASE"), 1] = True
        # encoded_phase[(phase[:] == "HOLD_PHASE"), 2] = True
        # output_frame = pd.DataFrame(encoded_phase, columns=["POINTING_PHASE NULL", "POINTING_PHASE START", "POINTING_PHASE HOLD"], index=filtered_dataframe.index.copy())
        encoded_phase = np.zeros((filtered_dataframe.shape[0]), dtype=np.int64)
        encoded_phase[(phase[:] != "HOLD_PHASE") & (phase[:] != "START_PHASE")] = 0
        encoded_phase[(phase[:] == "START_PHASE")] = 1
        encoded_phase[(phase[:] == "HOLD_PHASE")] = 2
        output_frame = pd.DataFrame(encoded_phase, columns=["POINTING_PHASE"], index=filtered_dataframe.index.copy())
    else:
        output_frame = filtered_dataframe.loc[:, out_features]
    shape_logs.append(f"output frame shape {phase.shape}")
    
    if input_frame.shape[0] != output_frame.shape[0]:
        print(f"Somehow the features ({input_frame.shape[0]}) and labels ({output_frame.shape[0]}) dataframes have different lengths... raw frame: {dataframe.shape}, filtered frame: {filtered_dataframe.shape}", "\n".join(shape_logs))

    # print("Float 64 values...", input_frame.dtypes, input_frame.values.dtype)
    return (input_frame.loc[:, in_features].values, output_frame.values, sequence_length)

def main():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("-d", "--training_data_dir",        type=Path,              help="Path to directory containing training data.")
    parser.add_argument("-a", "--annotations_file",         type=Path,              help="Path to file containing trial annotations")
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
    parser.add_argument("--checkpoint",                     type=Path, nargs="?",   help="Pick-up from a specific checkpoint",              default=None)
    args = parser.parse_args()

    # device = torch.cuda.device(0) if torch.cuda.is_available() else torch.cpu.current_device()
    # print(f"Using device: {device}")

    # print(list(trials.items())[0])

    empty_model_dir = None
    checkpoint_path = None
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    elif args.resume:
        last_trained_model_dir = sorted(listdir(args.export_dir), reverse=True)
        if len(last_trained_model_dir) < 1:
            print(f"Unable to locate any models in the provide export_dir: {args.export_dir}")
            parser.print_help()
            exit()
        last_trained_model_dir = join(args.export_dir, last_trained_model_dir[0])

        checkpoint_path = sorted([d for d in listdir(last_trained_model_dir) if d.endswith(".pt")], reverse=True)
        if len(checkpoint_path) < 1:
            print("No prior checkpoint exists, will create new dir for output.")
            empty_model_dir = last_trained_model_dir
            checkpoint_path = None
        else:
            checkpoint_path = join(last_trained_model_dir, checkpoint_path[0])

    if checkpoint_path is not None:
        args_file = join(dirname(checkpoint_path), "args.txt")
        args = parser.parse_args([f'@{args_file}'])
    
    if empty_model_dir:
        rmdir(empty_model_dir)

    input_features = []
    if args.input_features and isfile(args.input_features):
        with open(args.input_features, 'r') as input_features_file:
            for line in input_features_file:
                input_features.append(line.rstrip("\n"))
    print(input_features)
    print(f"Using {len(input_features)} input features")

    output_features = []
    if args.output_features :
        if isfile(args.output_features):
            with open(args.output_features, 'r') as output_features_file:
                for line in output_features_file:
                        output_features.append(line.rstrip("\n"))
        else:
            print("Unable to locate output features file")
    # print(output_features)
    if args.export_dir is None:
        print("Export dir not given.")
        parser.print_help()
        exit(1)

    # meta_params
    epoch_count = 50 # This a meta param?
    batch_size = args.batch_size # This a meta param?
    window_size = -1
    window_overlap = 10
    ## LSTM
    hidden_state_size = 16
    lstm_layers = 16
    expected_sequence_length = 450 // args.resample if args.resample else 450
    ## TCN
    kernel_size = 3

    architecture = "LSTM" if args.lstm or not args.tcn else "TCN"

    output_channels = 3

    # dataset construction (dataframes are loaded lazily (only when needed) and cached (can limit number loaded, exchanging mem usage for CPU))
    dataset_builder = PointingDatasetBuilder(args.training_data_dir, args.annotations_file, lambda df: get_features(df, input_features, output_features, "SKIP", expected_sequence_length), args.predict_last_frame_only, window_size, window_overlap, args.cache_limit)
    if args.resample:
        dataset_builder = dataset_builder.resample(args.resample)
        print(f"r: {args.resample}, windows:", len(dataset_builder.windows))
    dataset = dataset_builder.build()

    # nan_frame_count = 0
    # frame_count = 0
    # nan_feature_counts = {

    # }
    # with Progress() as p_bar:
    #     c_task = p_bar.add_task(f"Checking Dataset data dropout", total=len(dataset))
    #     for i in range(len(dataset)):
    #         td, tlabels, annotations = dataset[i]
    #         features = input_features
    #         nan_cells = np.isnan(td)
    #         nan_frames = np.any(nan_cells, axis = 0)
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

    # print(f"Missing Data Analysis | NaN Frame Percentage: {nan_frame_count / frame_count:.5f}%\n{',\n'.join([f'{a}{b[0]:.4f}' for a, b in nan_feature_counts.items()])}")

    # exit()
    train_indices, validation_indices, test_indices = dataset.split_dataset(0.8, 0.8, [
        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1],
        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][0],
        # lambda a: "TRUE" if a[PointingDatasetBuilder.DOMINANT_HAND] == a[PointingDatasetBuilder.POINTING_HAND] else "FALSE"
    ])

    train_loader = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))# [0:50]))
    validation_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(validation_indices))# [0:50]))
    test_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(test_indices))# [0:50]))

    match architecture:
        case "LSTM":
            model = LSTMPointingClassifier(len(input_features), output_channels, hidden_state_size, lstm_layers, 'cuda')
        case "TCN":
            model = TCNPointingClassifier([len(input_features), len(input_features) // 2, len(input_features) // 4, output_channels], kernel_size, 0.2, 'cuda')
            # model = TCNPointingClassifier([window_size, window_size // 2, window_size // 4, output_channels], kernel_size, 0.2, 'cuda')

    loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array([0.4717283951, 1.8953373016, 2.8366740906], dtype=np.float32), device='cuda'))
    optimiser = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
    padding = True

    output_dir = train_model(model, (train_loader, validation_loader), loss, optimiser, args.export_dir, padding, sys.argv, epoch_count = epoch_count, last_checkpoint_path=checkpoint_path)
    # train_one_epoch(0, loss, train_loader, optimiser, model)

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

    model.eval()
    average_test_loss = 1_000_000
    with torch.no_grad():
        running_tloss = 0
        for i, tdata in enumerate(test_loader):
            tinputs, tlabels, tseq_lengths, annotations = tdata
            tinputs = tinputs.to("cuda:0")
            tlabels = tlabels.to("cuda:0")

            toutputs = model(tinputs, tseq_lengths if padding else None)

            if padding:
                toutputs = toutputs.view(-1, toutputs.size(-1))  # Flatten outputs for loss calculation
                tlabels = tlabels[:, :toutputs.size(0), :].view(-1)
                toutputs_list = torch.argmax(toutputs.to("cpu"), dim=1).numpy().tolist()
                tlabels_list = tlabels.to("cpu").numpy().tolist()
            else:
                toutputs_list = torch.argmax(toutputs.to("cpu"), dim=2).numpy().tolist()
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

            running_tloss += tloss

        average_test_loss = running_tloss / (i+1)
        print(f"  | Loss - test: {average_test_loss:.6f}")

        classes = ["NULL", "START", "HOLD"]
        fig, axes = plt.subplots(ncols=3, figsize=(16,9))
        fig.suptitle("Behaviour Confusion Matrices")
        
        # print(outstretched_eval["ACTUAL"], outstretched_eval["PREDICTION"])
        outstretched_cm = confusion_matrix(outstretched_eval["ACTUAL"], outstretched_eval["PREDICTION"])
        outstretched_cm = ConfusionMatrixDisplay(outstretched_cm, display_labels=classes)
        outstretched_cm.plot(ax=axes[0])
        axes[0].set_title("Outstretched")

        proximal_cm = confusion_matrix(proximal_eval["ACTUAL"], proximal_eval["PREDICTION"])
        proximal_cm = ConfusionMatrixDisplay(proximal_cm, display_labels=classes)
        proximal_cm.plot(ax=axes[1])
        axes[1].set_title("Proximal")

        hipfire_cm = confusion_matrix(hipfire_eval["ACTUAL"], hipfire_eval["PREDICTION"])
        hipfire_cm = ConfusionMatrixDisplay(hipfire_cm, display_labels=classes)
        hipfire_cm.plot(ax=axes[2])
        axes[2].set_title("Hip-Fire")

        fig.savefig(join(output_dir, "ConfusionMatrix.png"))
        plt.close(fig)

        fig, axes = plt.subplots(ncols=2, figsize=(16,9))
        fig.suptitle("Training Loss")
        
        batch_losses = pd.read_csv(join(output_dir, "TLoss.csv"), names=["Epoch", "Batch", "Loss"])
        batch_losses = batch_losses.groupby("Epoch")
        # batch_losses["Epoch"] = np.arrange()
        validation_losses = pd.read_csv(join(output_dir, "VLoss.csv"), names=["Epoch", "Loss"])

        for e, l in batch_losses:
            axes[0].plot(l["Batch"].values, l["Loss"].values, label = e)
        axes[0].set_title(f"Training loss per 100 batches (n={batch_size})")
        axes[0].set_xlabel("Batch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        axes[1].plot(validation_losses["Epoch"].values, validation_losses["Loss"])
        axes[1].set_title("Validation loss per Epoch")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        fig.savefig(join(output_dir, "Losses.png"))
        plt.close(fig)

if __name__ == '__main__':
    main()