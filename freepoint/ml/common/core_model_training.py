## Util
from rich.progress import Progress
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, root_mean_squared_log_error
import math
import traceback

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
from torch.utils.data import DataLoader
import torch.optim as optim

### Util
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
def pad(df, expected_sequence_length, tailing=True, dtype=np.float32):
        missing_rows = expected_sequence_length - df.shape[0]
        if expected_sequence_length < df.shape[0]:
            print(f"Somehow ended-up with a dataframe rows ({df.shape[0]}) exceeding the expected length ({expected_sequence_length})")
        if missing_rows == 0:
            return df
        index_cadence = df.index[1] - df.index[0]
        missing_index = np.array([df.index[-1]+((i+1)*index_cadence) for i in range(missing_rows)], dtype=int)
        missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=dtype)
        missing_rows = pd.DataFrame(missing_rows, columns=df.columns, index=missing_index)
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
    nan_frames = np.any(nan_index, axis=1)
    if phase_frame_indices is not None:
        for k in phase_frame_indices.keys():
            phase_frame_indices[k] = phase_frame_indices[k] - np.sum(nan_frames[:phase_frame_indices[k]])

        # TODO: log shift in gesture phase indices
    
    # remove nan values
    return df.loc[~nan_frames, :], phase_frame_indices

def fill_nan(df, in_features, out_features, expected_trial_length, log, phase_frame_indices):
    features_in_dataset = [f for f in in_features if f in df]
    missing_features = list(set(in_features) - set(features_in_dataset))
    if len(missing_features) > 0:
        # input_frame = pad(input_frame, 1, missing_features)
        # print(f"Trial is missing features {log[1]}")
        save_logs(log, "ERROR", f"Features are missing: {missing_features}")
        return None, phase_frame_indices
    
    if df.shape[0] < expected_trial_length:
        prepadded_shape = df.shape[0]
        df = pad(df, expected_trial_length)
        save_logs(log, "WARNING", f"Trial data is padded (tail) from {prepadded_shape} to {df.shape}")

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
        # print(f"Unable to fill missing data {log[1]}")
        # filtered_dataframe.loc[:, features_in_dataset] = filtered_dataframe[features_in_dataset].fillna(0., inplace=False)
        save_logs(log, "ERROR", "Unable to fill data as too much is missing")
        return None, phase_frame_indices
    # If we are batching we want data to be padded to the same length, e.g. all sequences in the batch must have the same length
    
    return df, phase_frame_indices

### Plotting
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

# Model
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
        
    def forward(self, x):
        # print(f"Block TCN Tensor shape: {x.shape}")
        out = (self.net(x).unsqueeze(2)).squeeze(2)
        # out = self.net(x)
        # res = x if self.downsample is None else self.downsample(x)
        return self.relu(out)

### Training
## Training Util
def negative_log_likelihood_loss(dists, labels):
    mean = dists[..., :2] #[..., None]
    
    # std.dev. for yaw and pitch
    std = dists[..., 2:] #[..., None]
    # ensure we always obtain a positive value for the std
    
    normals = torch.distributions.Independent(torch.distributions.Normal(mean, std), 1)
    return -normals.log_prob(labels).mean()

def test_model(model, test_dataset, padding, model_tuning_dir):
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
                cv_loss = model.calc_loss(tlabels_list, toutputs_list)
                validation_logs.write(f",E{i},{cv_loss:.6f}\n")
            p_bar.advance(t_task)
        plot_stats({"Outstretched": outstretched_eval, "Proximal": proximal_eval, "HipFire": hipfire_eval, "Overall": cm}, None, None, model_tuning_dir)

## Parameter Tuning
def halving_random_parameter_search(
    model, training_data_dirs, input_feature_lists, output_features, expected_trial_length,
    sample_rate, checkpoint_dir, cache_limit, classification, feature_extractor,
    trials=None, batch_size=128, halving_rounds = 5, max_dataset_ratio=0.4, max_epoch_count=10, halving_factor=1.5, epsilon=5e-3, lr=2e-3
):
    model_tuning_dir = join(checkpoint_dir, "Tuning")
    if not isdir(model_tuning_dir):
        mkdir(model_tuning_dir)
    # feature_processing_log_file = join(model_tuning_dir, "trial_extraction_logs")
    # gap_filling_log_file = join(model_tuning_dir, "gap_filling_logs")
    dataset_builder_log_file = join(model_tuning_dir, "dataset_builder_logs")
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
        best_loss = 1_000_000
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
            nan_strategy = model.nan_strategy(hp["input_features"], output_features, None, expected_trial_length)

            # Avoid reloading the cached data if the dataset i/o hasn't changed.
            different_params = [k for k in dataset_parameter_keys if k not in previous_hp or hp[k] != previous_hp[k]]
            if len(different_params) > 0:
                data_cache = OrderedDict()
                dataset_builder = PointingDatasetBuilder(
                    training_data_dirs, 
                    data_cache,
                    nan_strategy,
                    lambda df, trial_key: feature_extractor(df, hp["input_features"], output_features, hp.get("window_size", None), hp.get("predicted_frames", -1), None), 
                    hp.get("predicted_frames", -1), 
                    hp.get("window_size", -1),
                    cache_limit,
                    frame_restrictions=PointingDatasetBuilder.PREDICT_HOLD if hp.get("predicted_frames", -1) > 0 else PointingDatasetBuilder.HOLD_ONLY,
                    sample_rate=sample_rate,
                    trials=trials
                )
                print(f"    | Building Dataset with new parameters.")
                
                with Progress() as p_bar:
                    dataset = dataset_builder.build(progress_bar=p_bar, log_file=f"{dataset_builder_log_file}-{halving_iteration}-{hpg_idx}.tsv")
            else:
                print(f"    | Reusing dataset as no relevant parameters adjusted.")
            previous_hp = {**hp}

            print(f"    | Splitting Dataset for Leave N Out Cross Validation.")
            cv_folds = dataset.lnocv_split_dataset(
                3, 
                # [lambda a: a[PointingDatasetBuilder.CLUSTER]], 
                [lambda a: a[PointingDatasetBuilder.DATASET_ID], lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1]], 
                (dataset_limit, [lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1], lambda a: a[PointingDatasetBuilder.DATASET_ID]])
            )

            cv_losses = []
            for i, (train_indices, validate_indices, fields) in enumerate(cv_folds):
                print(f"    |\n    | Leave N Out Fold {i+1} / {len(cv_folds)} (T:{train_indices.shape[0]}, V:{validate_indices.shape[0]})\n      | {fields}")
                # update the model to use the new parameters
                model.from_hyperparams(**hp)
                model.build_network()
                optimiser = optim.SGD(model.parameters(), lr=lr, momentum=0.5)
                train_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices), collate_fn=PointingDataset.collate)
                validate_dataset = DataLoader(dataset, batch_size, sampler=torch.utils.data.SubsetRandomSampler(validate_indices), collate_fn=PointingDataset.collate)
                
                # print(train_dataset.dataset[0])
                v_loss, _ = train_model(model, (train_dataset, validate_dataset), optimiser, None, epoch_count, epsilon = epsilon, patience=3, classification=classification)
                cv_losses.append(v_loss)
            avg_cv_loss = np.nanmean(cv_losses)
            hpg_logs.append([hpg_idx, avg_cv_loss])
            with open(halving_logs_path, 'a') as hpg_log_file:
                hpg_log_file.write(f"{hpg_idx},{avg_cv_loss}\n")

            if avg_cv_loss < best_loss:
                print(f"    | New Optimal {grid_name} Identified (Last Best: {best_loss:.4f} Vs New Best: {avg_cv_loss:.4f})")
                                
                feature_file  = join(checkpoint_dir, f"{grid_name}.json")
                with open(feature_file , 'w') as hpf:
                    json.dump(hp, hpf)
        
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
            json.dump(samples, hpg_file, cls=json_serialize)
    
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
def train_one_epoch(epoch_index, training_loader: DataLoader, optimizer, model, checkpoint_dir):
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
            inputs, labels, seq_lengths, _, dropped = data
            if len(dropped) > 0:
                    print(f"The following trials were dropped from the batch, check logs for cause - {dropped}")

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
            loss = model.calc_loss(outputs, labels)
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

def train_model(model: nn.Module, datasets, optimizer, checkpoint_dir, epoch_count = 50, last_checkpoint_path = None, plot_dir = None, epsilon = None, patience = 20, classification=True):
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
        avg_loss = train_one_epoch(epoch_number, datasets[0], optimizer, model, checkpoint_dir)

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
                vinputs, vlabels, vseq_lengths, _, dropped = vdata
                if len(dropped) > 0:
                    print(f"The following trials were dropped from the batch, check logs for cause - {dropped}")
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
                vloss = model.calc_loss(voutputs, vlabels)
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



