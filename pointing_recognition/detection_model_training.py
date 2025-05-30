## Util
import argparse
import datetime

## Data
from os.path import isfile, isdir, join
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import product
from pointing_dataset import PointingDataset, PointingDatasetBuilder

## Torch ML
### Model
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
# from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset

### Training
import torch.optim as optim
# from torch.utils.tensorboard import SummaryWriter

# TODO:
# - define the different models we want to train for both detection of pointing gestures and for prediction of pointing direction.
# - We want to look at training LSTM and TCN models (using sliding windows with between 20-50% overlap)
# - We want to train the models individually, using arguments to specify which model we want to train (such that script can be run in parallel on cloud machine)
# - input data is in the path format of '$dataset_root_path/$participant_id/Augmented/$trial_idx', wherein $dataset_root_path is given as a script argument, $participant_id is derived from the directories within the dir at $dataset_root_path, and $trial_idx is the name of each given file present in '$dataset_root_path/$participant_id/Augmented/'
# - Each trial contains 300-450 frames of data, which have the output values/classes labelled in a subset of frames, such that the predicted value is NULL/NaN if there is nothing to detect, or a class or value if there is something to predict (names of columns to be determined)
# - Given we are training on temporal data, each trial should be split into sliding windows, and windows should be created starting from several offsets relative to the sliding window size, and the first frame in the trial that is labelled as the HOLD_PHASE in the POINTING_PHASE column.
# - Data should be split into 80/20 training / test subsets, with the training set further split into 80/20 training / validation subsets.
#   - Training should explore k-fold cross validation, as

class LSTMPointingClassifier(nn.Module):
    def __init__(self, input_features, window_size):
        super().__init__()
        self.lstm1 = nn.LSTM(input_features, 20, 2)
        # self.conv1 = nn.Conv2d(1, 6, 5)
        # self.pool = nn.MaxPool2d(2, 2)
        # self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(20, 1)
        # self.fc2 = nn.Linear(120, 84)
        # self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x, _ = self.lstm1(x)
        # x = self.linear(x)
        # x = x.view(-1, 16 * 4 * 4)
        x = F.relu(self.fc1(x))
        # x = F.relu(self.fc2(x))
        # x = self.fc3(x)
        return x
    
class TCNPointingClassifier(nn.Module):
    def __init__(self, input_features, window_size, kernel_size = 3):
        super().__init__()
        padding = kernel_size-1
        self.conv1 = nn.Conv1d(input_features, 6, kernel_size=kernel_size, stride=1, padding=)
        self.pad = torch.nn.ZeroPad2d((padding, 0, 0, 0))
        self.conv2 = nn.Conv1d(input_features, 6, 3)
        # self.pool = nn.MaxPool2d(2, 2)
        # self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(20, 1)
        # self.fc2 = nn.Linear(120, 84)
        # self.fc3 = nn.Linear(84, 10)
        self.net = nn.Sequential()

    def forward(self, x):
        x = self.net(x.unsqueeze(2)).squeeze(2)
        # x = self.linear(x)
        # x = x.view(-1, 16 * 4 * 4)
        x = F.relu(x+x)
        # x = F.relu(self.fc2(x))
        # x = self.fc3(x)
        return x

def train_one_epoch(epoch_index, loss_fn, training_loader, optimizer, model):
    running_loss = 0.
    last_loss = 0.

    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    for i, data in enumerate(training_loader):
        # Every data instance is an input + label pair
        inputs, labels = data

        # Zero your gradients for every batch!
        optimizer.zero_grad()

        # Make predictions for this batch
        outputs = model(inputs)

        # Compute the loss and its gradients
        loss = loss_fn(outputs, labels)
        loss.backward()

        # Adjust learning weights
        optimizer.step()

        # Gather data and report
        running_loss += loss.item()
        if i % 1000 == 999:
            last_loss = running_loss / 1000 # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(training_loader) + i + 1
            # tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.

    return last_loss

def train_model(model, datasets, loss_fn, training_loader, optimizer):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    # writer = SummaryWriter('runs/fashion_trainer_{}'.format(timestamp))
    epoch_number = 0

    EPOCHS = 5

    best_vloss = 1_000_000.

    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch_number + 1))

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_number, loss_fn, training_loader, optimizer, model)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and using population
        # statistics for batch normalization.
        model.eval()

        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(datasets[1]):
                vinputs, vlabels = vdata
                voutputs = model(vinputs)
                vloss = loss_fn(voutputs, vlabels)
                running_vloss += vloss

        avg_vloss = running_vloss / (i + 1)
        print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

        # Log the running loss averaged per batch
        # for both training and validation
        # writer.add_scalars('Training vs. Validation Loss',
        #                 { 'Training' : avg_loss, 'Validation' : avg_vloss },
        #                 epoch_number + 1)
        # writer.flush()

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = 'model_{}_{}'.format(timestamp, epoch_number)
            torch.save(model.state_dict(), model_path)

        epoch_number += 1

def get_features(dataframe, features):
    return dataframe[features].values

def main():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs")
    parser.add_argument("-d", "--training_data_dir",        type=Path,              help="Path to directory containing training data.")
    parser.add_argument("-a", "--annotations_file",         type=Path,              help="Path to file containing trial annotations")
    parser.add_argument("-i", "--input_features",           type=Path, nargs="?",   help="Path to file containing list of input features")
    parser.add_argument("-o", "--output_features",          type=Path,              help="Path to file containing list of output features")
    parser.add_argument("-s", "--split",                    type=Path, nargs="?",   help="Percentage of trials for training.",              default=80)
    parser.add_argument("-r", "--resample",                 type=Path, nargs="*",   help="Percentage of trials for training.",              default=None)
    parser.add_argument("-1", "--predict_last_frame_only",                          help="Model predict last frame only?",                  default=False, action='store_const', const=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # trials = PointingDataset.__fetchtrials__(args.training_data_dir, args.annotations_file)
    # print(list(trials.items())[0])

    input_features = []
    if args.input_features and isfile(args.input_features):
        with open(args.input_features, 'r') as input_features_file:
            for line in input_features_file:
                input_features.append(line.rstrip("\n"))
    # print(input_features)

    output_features = []
    if args.output_features and isfile(args.output_features):
        with open(args.output_features, 'r') as output_features_file:
           for line in output_features_file:
                output_features.append(line.rstrip("\n"))
    # print(output_features)

    # meta_params
    batch_size = 32
    window_size = 32
    window_overlap = 4

    # dataset construction (lazy loaded into memory)
    # TODO: Need to create data loader, as dataset is already batching data...
    #   Or need to change return of __getitem__???
    dataset_builder = PointingDatasetBuilder(args.training_data_dir, args.annotations_file, lambda df: get_features(df, input_features), lambda df: get_features(df, output_features), args.predict_last_frame_only, window_size, window_overlap)
    if args.resample:
        for r in args.resample:
            dataset_builder.resample(r)
    dataset = dataset_builder.build()

    # TODO: might want to do LOOCV for specific target clusters for validation, to ensure the model isn't learning to interact with specific positions.

    train_indices, test_indices = dataset.split_dataset(0.8, [
        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1],
        lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][0],
        lambda a: "TRUE" if a[PointingDatasetBuilder.DOMINANT_HAND] == a[PointingDatasetBuilder.POINTING_HAND] else "FALSE"
    ])

    print(train_indices[0])
    
    train_loader = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))

    model = LSTMPointingClassifier(len(input_features), window_size)
    loss = torch.nn.CrossEntropyLoss()
    optimiser = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
    train_one_epoch(0, loss, train_loader, optimiser, model)


if __name__ == '__main__':
    main()