## Util
import argparse
import datetime
from rich.progress import Progress
from datetime import datetime
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

## Data
from os.path import isfile, isdir, join
from os import getpid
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
        
        self.fc = nn.Sequential(nn.Linear(hidden_size, num_classes, device=device), nn.Softmax(1))

   def forward(self, x):
        # h_0 = Variable(torch.zeros(
        #     (self.num_layers, x.size(0), self.hidden_size), dtype=np.float64))
        
        # c_0 = Variable(torch.zeros(
        #     (self.num_layers, x.size(0), self.hidden_size), dtype=np.float64))
        
        # Propagate input through LSTM
        ula, (h_out, c_out) = self.lstm(x)#, (h_0, c_0))
        
        # h_out = h_out.view(-1, self.hidden_siz
        out = self.fc(ula)        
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

def train_one_epoch(epoch_index, loss_fn, training_loader, optimizer, model, checkpoint_dir, timestamp, padded_data = False):
    def track_loss(running_loss, frequency):
        last_loss = running_loss / frequency # average loss per batch
        print('  batch {} loss: {}'.format(i+1, last_loss))
        return last_loss

    running_loss = 0.
    last_loss = 0.

    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    length = len(training_loader)
    print(f"Training with PID: {getpid()}, batches within epoch: {length}")
    loss_output_frequency = 100
    with Progress() as p_bar:
        c_task = p_bar.add_task(f"Training LSTM (Epoch {epoch_index})", total=length)
        for i, data in enumerate(training_loader):
            # Every data instance is an input + label pair
            inputs, labels, _ = data
            # if padded_data:
            #     # seq_lengths = LongTensor(zip(list(map(len, inputs)), [len(inputs[0][0]) for x in range(len(inputs))]))
            #     seq_lengths = LongTensor([[np.sum(x.numpy()[:,0] != -1000), len(x[0])] for x in inputs])
            #     seq_tensor = Variable(torch.zeros((len(inputs), seq_lengths.max(), len(inputs[0][0])))).float()
            #     for idx, (seq, seqlen) in enumerate(zip(inputs, seq_lengths)):
            #         print(seq_tensor.numpy().shape, seqlen.numpy().shape, seq.numpy().shape)
            #         seq_tensor[idx, :seqlen[0], :] = FloatTensor(seq.float())
            #     seq_lengths, perm_idx = seq_lengths.sort(0, descending=True)
            #     inputs = seq_tensor[perm_idx]
                # inputs = pack_padded_sequence(inputs, seq_lengths.cpu().numpy(), batch_first=True)
            inputs = inputs.to("cuda:0")
            labels = labels.to("cuda:0")
            # print(f"inputs nan: {torch.isnan(inputs).any()}, {torch.isnan(labels).any()}")
            
            # Zero your gradients for every batch!
            optimizer.zero_grad()

            # Make predictions for this batch
            outputs = model(inputs)
            # unpack your output if required
            # if padded_data:
            #     outputs, input_sizes = pad_packed_sequence(outputs, batch_first=True)
            # Compute the loss and its gradients
            loss = loss_fn(outputs, labels)
            loss.backward()

            # Adjust learning weights
            optimizer.step()

            # Gather data and report
            running_loss += loss.item()
            # print(outputs.shape, running_loss)
            if i % loss_output_frequency == loss_output_frequency-1:
                last_loss = track_loss(running_loss, loss_output_frequency)
                with open(join(checkpoint_dir, f'{model.name}-{timestamp}-TLoss'), 'a') as training_logs:
                    training_logs.write(f"E{epoch_index},{i+1},{last_loss:.6f}\n")
                running_loss = 0.
            
            p_bar.update(c_task, advance=1)

    if i % loss_output_frequency != loss_output_frequency-1:
        last_loss = track_loss(running_loss, (i % loss_output_frequency)+1)
        with open(join(checkpoint_dir, f'{model.name}-{timestamp}-TLoss'), 'a') as training_logs:
            training_logs.write(f"E{epoch_index},{i+1},{last_loss:.6f}\n")

    return last_loss

def train_model(model, datasets, loss_fn, optimizer, checkpoint_dir, padding):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    # writer = SummaryWriter('runs/fashion_trainer_{}'.format(timestamp))
    EPOCHS = 20

    best_vloss = 1_000_000.

    for epoch_number in range(EPOCHS):
        print(f'{model.name} | EPOCH {epoch_number}')

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_number, loss_fn, datasets[0], optimizer, model, checkpoint_dir, timestamp, padding)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and using population
        # statistics for batch normalization.
        model.eval()

        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(datasets[1]):
                vinputs, vlabels, _ = vdata
                vinputs = vinputs.to("cuda:0")
                vlabels = vlabels.to("cuda:0")
                voutputs = model(vinputs)
                vloss = loss_fn(voutputs, vlabels)
                running_vloss += vloss

        avg_vloss = running_vloss / (i + 1)
        print(f'{model.name} | LOSS train {avg_loss} valid {avg_vloss}')

        # Log the running loss averaged per batch
        # for both training and validation
        # writer.add_scalars('Training vs. Validation Loss',
        #                 { 'Training' : avg_loss, 'Validation' : avg_vloss },
        #                 epoch_number + 1)
        # writer.flush()
        with open(join(checkpoint_dir, f'{model.name}-{timestamp}-VLoss'), 'a') as validation_logs:
            validation_logs.write(f"E{epoch_number},{avg_vloss:.6f}\n")

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = f'{model.name}-{timestamp}-{epoch_number}.pt'
            torch.save(model.state_dict(), join(checkpoint_dir, model_path))

def pad(df, window_size):
    padding = np.zeros((window_size-df.shape[0], df.shape[1]))
    padding.fill(-5)
    return pd.concat([df, pd.DataFrame(padding, columns=df.columns.copy())], ignore_index=True, axis=0)

def get_features(dataframe, infeatures, outfeatures, nan_strategy = "SKIP", window_size = 450):
    features_in_dataset = [f for f in infeatures if f in dataframe]
    missing_features = list(set(infeatures) - set(features_in_dataset))
    
    # TODO: Make sure to record any cases where data is gap-filled or removed...
    extracted_infeatures = dataframe.loc[:, features_in_dataset]
    if len(missing_features) > 0:
        extracted_infeatures[missing_features] = np.zeros((dataframe.shape[0], len(missing_features)))

    if extracted_infeatures.shape[0] < window_size:
        extracted_infeatures = pad(extracted_infeatures, window_size)

    if "SKIP" in nan_strategy:
        extracted_infeatures = pad(extracted_infeatures.loc[~extracted_infeatures[features].isnull().any(axis=1), features], window_size)
    elif "FORWARD_FILL" == nan_strategy:
        pass
    
    float64_cols = list(extracted_infeatures.select_dtypes(include='float64'))
    if len(float64_cols) > 0:
        extracted_infeatures[float64_cols] = extracted_infeatures.loc[:, float64_cols].astype('float32')
        
    return extracted_infeatures.loc[:, features].values

def get_input_features(dataframe, features, nan_strategy = "SKIP", window_size = 450):
    features_in_dataset = [f for f in features if f in dataframe]
    missing_features = list(set(features) - set(features_in_dataset))
    
    # TODO: Make sure to record any cases where data is gap-filled or removed...
    extracted_features = dataframe.loc[:, features_in_dataset]
    if len(missing_features) > 0:
        extracted_features[missing_features] = np.zeros((dataframe.shape[0], len(missing_features)))

    if extracted_features.shape[0] < window_size:
        extracted_features = pad(extracted_features, window_size)

    if "SKIP" in nan_strategy:
        extracted_features = pad(extracted_features.loc[~extracted_features[features].isnull().any(axis=1), features], window_size)
    elif "FORWARD_FILL" == nan_strategy:
        pass
    
    float64_cols = list(extracted_features.select_dtypes(include='float64'))
    if len(float64_cols) > 0:
        extracted_features[float64_cols] = extracted_features.loc[:, float64_cols].astype('float32')
        
    return extracted_features.loc[:, features].values

def get_output_features(dataframe, features, infeatures, nan_strategy = "SKIP", window_size = 450):
    # print(features)
    extracted_features = dataframe.loc[:, features]
    
    if "POINTING_PHASE" in features:
        if "SKIP" in nan_strategy:
            extracted_features = pad(extracted_features.loc[~dataframe[[f for f in infeatures if f in dataframe]].isnull().any(axis=1), features], window_size)
        phase = extracted_features.loc[:, "POINTING_PHASE"].values
        extracted_features.drop("POINTING_PHASE", axis=1, inplace=True)
        encoded_phase = np.zeros((extracted_features.shape[0], 3))
        encoded_phase[(phase[:] != "HOLD_PHASE") & (phase[:] != "START_PHASE"), 0] = True
        encoded_phase[(phase[:] == "START_PHASE"), 1] = True
        encoded_phase[(phase[:] == "HOLD_PHASE"), 2] = True
        extracted_features[["POINTING_PHASE NULL", "POINTING_PHASE START", "POINTING_PHASE HOLD"]] = encoded_phase

    # print(extracted_features.shape)
    if extracted_features.shape[0] < window_size:
        extracted_features = pad(extracted_features, window_size)
    # print(extracted_features.shape)
    
    return extracted_features.values


def main():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs")
    parser.add_argument("-d", "--training_data_dir",        type=Path,              help="Path to directory containing training data.")
    parser.add_argument("-a", "--annotations_file",         type=Path,              help="Path to file containing trial annotations")
    parser.add_argument("-i", "--input_features",           type=Path, nargs="?",   help="Path to file containing list of input features")
    parser.add_argument("-o", "--output_features",          type=Path,              help="Path to file containing list of output features")
    parser.add_argument("-e", "--export_dir",               type=Path,              help="Path to directory to save checkpoints")
    parser.add_argument("-s", "--split",                    type=int, nargs="?",    help="Percentage of trials for training.",              default=80)
    parser.add_argument("-c", "--cache_limit",              type=int,               help="Size of cache for trial data.",                   default=1024)
    parser.add_argument("-b", "--batch_size",               type=int,               help="Size of batches for training",                    default=128)
    parser.add_argument("-r", "--resample",                 type=int, nargs="?",    help="Factor with which to downsample data.",           default=None)
    parser.add_argument("-1", "--predict_last_frame_only",                          help="Model predict last frame only?",                  default=False, action='store_const', const=True)
    args = parser.parse_args()

    device = torch.cuda.device(0) if torch.cuda.is_available() else torch.cpu.current_device()
    print(f"Using device: {device}")

    # print(list(trials.items())[0])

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
    batch_size = args.batch_size # This a meta param?
    window_size = -1
    window_overlap = 10
    ## LSTM
    hidden_state_size = 16
    lstm_layers = 16
    ## TCN
    kernel_size = 3

    output_channels = 3

    # dataset construction (dataframes are loaded lazily (only when needed) and cached (can limit number loaded, exchanging mem usage for CPU))
    dataset_builder = PointingDatasetBuilder(args.training_data_dir, args.annotations_file, lambda df: get_features(df, input_features, "SKIP"), lambda df: get_output_features(df, output_features, input_features, "SKIP"), args.predict_last_frame_only, window_size, window_overlap, args.cache_limit)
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

    # print(train_indices[0])
    
    train_loader = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))# [0:50]))
    validation_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(validation_indices))# [0:50]))
    test_loader = DataLoader(dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(test_indices))# [0:50]))
    # print(len(train_loader), len(validation_loader), len(test_loader))

    model = LSTMPointingClassifier(len(input_features), output_channels, hidden_state_size, lstm_layers, 'cuda')
    # model = TCNPointingClassifier([len(input_features), len(input_features) // 2, len(input_features) // 4, output_channels], kernel_size, 0.2, 'cuda')
    # model = TCNPointingClassifier([window_size, window_size // 2, window_size // 4, output_channels], kernel_size, 0.2, 'cuda')
    # model.to("cuda:0")
    loss = torch.nn.CrossEntropyLoss()
    optimiser = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
    train_model(model, (train_loader, validation_loader), loss, optimiser, args.export_dir, True)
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
            tinputs, tlabels, annotations = tdata
            t_labels_list = tlabels.numpy().tolist()
            tinputs = tinputs.to("cuda:0")
            tlabels = tlabels.to("cuda:0")
            toutputs = model(tinputs)
            tloss = loss(toutputs, tlabels)
            toutputs_list = toutputs.to("cpu").numpy().tolist()
            
            match annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1][0]:
                case "OUTSTRETCHED":
                    outstretched_eval["ACTUAL"].extend(t_labels_list)
                    outstretched_eval["PREDICTION"].extend(toutputs_list)
                case "PROXIMAL":
                    proximal_eval["ACTUAL"].extend(t_labels_list)
                    proximal_eval["PREDICTION"].extend(toutputs_list)
                case "HIP-FIRE":
                    hipfire_eval["ACTUAL"].extend(t_labels_list)
                    hipfire_eval["PREDICTION"].extend(toutputs_list)

            running_tloss += tloss

        average_test_loss = running_tloss / (i+1)
        print(f"Test Loss: {average_test_loss}")

        classes = ["NULL", "START", "HOLD"]
        fig, axes = plt.subplots(ncols=3)
        fig.suptitle("Behaviour Confusion Matrices")
        
        print(outstretched_eval["ACTUAL"], outstretched_eval["PREDICTION"])
        outstretched_cm = confusion_matrix(outstretched_eval["ACTUAL"], outstretched_eval["PREDICTION"])
        outstretched_cm = ConfusionMatrixDisplay(outstretched_cm, display_labels=classes)
        outstretched_cm.plot(ax=axes[0])
        axes[0].set_title("Outstretched")

        proximal_cm = confusion_matrix(proximal_eval["ACTUAL"], proximal_eval["PREDICTION"])
        proximal_cm = ConfusionMatrixDisplay(proximal_cm, display_labels=classes)
        proximal_cm.plot(ax=axes[1])
        axes[0].set_title("Proximal")

        hipfire_cm = confusion_matrix(hipfire_eval["ACTUAL"], hipfire_eval["PREDICTION"])
        hipfire_cm = ConfusionMatrixDisplay(hipfire_cm, display_labels=classes)
        hipfire_cm.plot(ax=axes[2])
        axes[0].set_title("Hip-Fire")

        fig.savefig(join(args.export_dir, "ConfusionMatrix.png"))

if __name__ == '__main__':
    main()