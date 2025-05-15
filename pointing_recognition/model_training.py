import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
from itertools import product

# TODO:
# - define the different models we want to train for both detection of pointing gestures and for prediction of pointing direction.
# - We want to look at training LSTM and TCN models (using sliding windows with between 20-50% overlap)
# - We want to train the models individually, using arguments to specify which model we want to train (such that script can be run in parallel on cloud machine)
# - input data is in the path format of '$dataset_root_path/$participant_id/Augmented/$trial_idx', wherein $dataset_root_path is given as a script argument, $participant_id is derived from the directories within the dir at $dataset_root_path, and $trial_idx is the name of each given file present in '$dataset_root_path/$participant_id/Augmented/'
# - Each trial contains 300-450 frames of data, which have the output values/classes labelled in a subset of frames, such that the predicted value is NULL/NaN if there is nothing to detect, or a class or value if there is something to predict (names of columns to be determined)
# - Given we are training on temporal data, each trial should be split into sliding windows, and windows should be created starting from several offsets relative to the sliding window size, and the first frame in the trial that is labelled as the HOLD_PHASE in the POINTING_PHASE column.
# - Data should be split into 80/20 training / test subsets, with the training set further split into 80/20 training / validation subsets.
#   - Training should explore k-fold cross validation, as

# class SlidingWindowDataset(Dataset):
#     def __init__(self, data, labels, window_size, step_size):
#         self.data = data
#         self.labels = labels
#         self.window_size = window_size
#         self.step_size = step_size
#         self.windows = []
#         self.window_labels = []
#         self._create_windows()

#     def _create_windows(self):
#         for i in range(0, len(self.data) - self.window_size + 1, self.step_size):
#             window = self.data[i:i+self.window_size]
#             label = self.labels[i:i+self.window_size]
#             # Use majority label or first non-NaN label as window label
#             valid_labels = label[~np.isnan(label)]
#             if len(valid_labels) > 0:
#                 window_label = valid_labels[0]  # or use np.bincount for majority
#                 self.windows.append(window)
#                 self.window_labels.append(window_label)

#     def __len__(self):
#         return len(self.windows)

#     def __getitem__(self, idx):
#         return torch.tensor(self.windows[idx], dtype=torch.float32), torch.tensor(self.window_labels[idx], dtype=torch.long)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

def load_trial_data(trial_path, feature_cols, label_col):
    df = pd.read_csv(trial_path)
    data = df[feature_cols].values
    labels = df[label_col].values
    return data, labels

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', type=str, required=True)
    parser.add_argument('--model', type=str, default='lstm')
    parser.add_argument('--label_col', type=str, required=True)
    parser.add_argument('--feature_cols', nargs='+', required=True)
    args = parser.parse_args()

    # Hyperparameter grid
    param_grid = {
        'hidden_size': [32, 64],
        'num_layers': [1, 2],
        'learning_rate': [0.001, 0.0005],
        'window_size': [30, 50],
        'overlap': [0.2, 0.5],
    }

    # Prepare data: create windows per trial, not on concatenated data
    all_windows = []
    all_window_labels = []
    for participant_id in os.listdir(args.dataset_root):
        aug_dir = os.path.join(args.dataset_root, participant_id, 'Augmented')
        if not os.path.isdir(aug_dir):
            continue
        for trial_file in os.listdir(aug_dir):
            trial_path = os.path.join(aug_dir, trial_file)
            data, labels = load_trial_data(trial_path, args.feature_cols, args.label_col)
            for values in product(*param_grid.values()):
                params = dict(zip(param_grid.keys(), values))
                window_size = params['window_size']
                step_size = int(window_size * (1 - params['overlap']))
                # Generate windows for this trial
                for i in range(0, len(data) - window_size + 1, step_size):
                    window = data[i:i+window_size]
                    label_window = labels[i:i+window_size]
                    valid_labels = label_window[~np.isnan(label_window)]
                    if len(valid_labels) > 0:
                        window_label = valid_labels[0]
                        all_windows.append(window)
                        all_window_labels.append(window_label)
    all_windows = np.array(all_windows)
    all_window_labels = np.array(all_window_labels)

    # Split data (simple split for demonstration)
    num_samples = len(all_windows)
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    split = int(0.8 * num_samples)
    train_idx, test_idx = indices[:split], indices[split:]
    train_windows, test_windows = all_windows[train_idx], all_windows[test_idx]
    train_labels, test_labels = all_window_labels[train_idx], all_window_labels[test_idx]

    best_acc = 0
    best_params = None
    for values in product(*param_grid.values()):
        params = dict(zip(param_grid.keys(), values))
        # Use TensorDataset since windows are already created
        train_dataset = TensorDataset(torch.tensor(train_windows, dtype=torch.float32), torch.tensor(train_labels, dtype=torch.long))
        test_dataset = TensorDataset(torch.tensor(test_windows, dtype=torch.float32), torch.tensor(test_labels, dtype=torch.long))
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32)

        model = LSTMModel(
            input_size=len(args.feature_cols),
            hidden_size=params['hidden_size'],
            num_layers=params['num_layers'],
            num_classes=len(np.unique(train_labels[~np.isnan(train_labels)]))
        )
        # Calculate class imbalance for pos_weight
        num_positive = np.sum(train_labels == 1)
        num_negative = np.sum(train_labels == 0)
        if num_positive > 0:
            pos_weight = torch.tensor([num_negative / num_positive], dtype=torch.float32)
        else:
            pos_weight = torch.tensor([1.0], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'])

        # Simple training loop (1 epoch for demo)
        model.train()
        for X, y in train_loader:
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

        # Simple evaluation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in test_loader:
                outputs = model(X)
                _, predicted = torch.max(outputs.data, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        acc = correct / total
        print(f"Params: {params}, Test Acc: {acc}")
        if acc > best_acc:
            best_acc = acc
            best_params = params
    print(f"Best Params: {best_params}, Best Acc: {best_acc}")

if __name__ == '__main__':
    main()