## Util
from rich.progress import Progress
# from torchsummary import summary

## Data
import json
from os.path import isfile, isdir, join, dirname, basename
from os import getpid, mkdir, listdir, rmdir, remove
from pathlib import Path
from collections import OrderedDict
import numpy as np
import pandas as pd
from itertools import product
from ml.common.pointing_dataset import PointingDatasetBuilder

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

### Training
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

def train_model(model: nn.Module, datasets, loss_fn, optimizer, checkpoint_dir, padding, plot_stats, epoch_count = 20, last_checkpoint_path = None, plot_dir = None, epsilon = None, patience = 20):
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
            if loss_diff < epsilon:
                print(f"    | Early Exit, None of the last 5 runs have improved on the best loss by more than {epsilon} (Max: {max_loss:.4f}, Min: {min_loss:.4f}, Diff: {loss_diff}).")
                break

    return best_vloss, checkpoint_dir

####  Data loading and pre-processing  ####
def save_logs(log, level, msg):
    if log is not None:
        with open(log[0], 'a') as gap_fill_logs:
            gap_fill_logs.write(f"{level}\t{log[1]}\t{msg}\n")

def fill_nan(df, in_features, out_features, expected_sequence_length):
    features_in_dataset = [f for f in in_features if f in df]
    missing_features = list(set(in_features) - set(features_in_dataset))
    if len(missing_features) > 0:
        # input_frame = pad(input_frame, 1, missing_features)
        print(f"Trial is missing features {missing_features}")
        # save_logs(log, "ERROR", f"Features are missing: {missing_features}")
        return None
    
    if df.shape[0] < expected_sequence_length:
        missing_rows = expected_sequence_length - df.shape[0]
        missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=np.float64)
        missing_rows = pd.DataFrame(missing_rows, columns=df.columns)
        df = pd.concat((df, missing_rows), axis=0)

    nan_index = df[features_in_dataset].isnull()
    nan_frames = []
    nan_cols = []
    if np.any(nan_index):
        nan_frames = df.index[np.any(nan_index, axis=1)]
        nan_cols = df[features_in_dataset].columns[nan_index.any()].tolist()
        df.loc[:, features_in_dataset] = df[features_in_dataset].ffill(axis=0, inplace=False).values
        # save_logs(log, "WARNING", f"Fill Forward Performed - Filled Frames: {nan_frames}, Filled Columns: {nan_cols}")

    # if np.any(filtered_dataframe[features_in_dataset].isnull().values):
    #     filtered_dataframe.loc[:, features_in_dataset] = filtered_dataframe[features_in_dataset].bfill(axis=0, inplace=False)
    if np.any(df[features_in_dataset].isnull().values):
        print(f"Unable to fill missing data")
        # filtered_dataframe.loc[:, features_in_dataset] = filtered_dataframe[features_in_dataset].fillna(0., inplace=False)
        # save_logs(log, "ERROR", "Unable to fill data as too much is missing")
        return None
    # If we are batching we want data to be padded to the same length, e.g. all sequences in the batch must have the same length
    
    return df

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

def get_features(dataframe, in_features, out_features, expected_sequence_length, log=None):
    shape_logs = []
    # filtered_dataframe = dataframe
    shape_logs.append(f"Original dataframe shape {dataframe.shape}")
    # get class indexes from the single pointing phase column. Change to an N x C vector (where C is number of classes) with rows containing class probabilities if trying to predict likely class rather than specific class. Our data doesn't quite suit that, as we don't have fuzzy labels.
    
    sequence_length = dataframe.shape[0]
    # drop nan frames if we're expecting a fixed-length input (LSTM)
    if expected_sequence_length is not None:
        filtered_dataframe = dataframe.loc[~dataframe[in_features].isnull().any(axis=1), :]

        sequence_length = filtered_dataframe.shape[0]
    else:
        filtered_dataframe = dataframe

    output_frame = filtered_dataframe.loc[:, out_features]
    output_frame = output_frame.astype('int64')
    shape_logs.append(f"output frame shape {output_frame.shape}")

    input_frame = filtered_dataframe.loc[:, in_features]

    if expected_sequence_length is not None and sequence_length < expected_sequence_length:
        input_frame = pad(input_frame, expected_sequence_length)
        output_frame = pad(output_frame, expected_sequence_length, dtype=np.int64)

    float64_cols = list(input_frame.select_dtypes(include='float64'))
    if len(float64_cols) > 0:
        input_frame[float64_cols] = input_frame.loc[:, float64_cols].astype('float32')

    shape_logs.append(f"input frame shape post float64 => float32 conversion {input_frame.shape}")
    
    if input_frame.shape[0] != output_frame.shape[0]:
        print(f"Somehow the features ({input_frame.shape[0]}) and labels ({output_frame.shape[0]}) dataframes have different lengths... raw frame: {dataframe.shape}, filtered frame: {filtered_dataframe.shape}", "\n".join(shape_logs))
        return None, None, None
    # print(input_frame.dtypes, output_frame.dtypes)
    nan_input_cols = np.any(np.isnan(input_frame), axis=0)
    nan_output_cols = np.any(np.isnan(output_frame), axis=0)
    if np.any(nan_input_cols) or np.any(nan_output_cols):
        print(f"Either the input or output contains fields with missing values. Input - {np.sum(nan_input_cols)} cols, Output - {np.sum(nan_output_cols)} cols")
        return None, None, None
    
    float64_cols = list(input_frame.select_dtypes(include='float64'))

    return (input_frame.loc[:, in_features].values, output_frame.values, sequence_length)


# def pad(df, expected_sequence_length, axis=0, columns=None, dtype=np.float32):
#         padding = np.zeros((expected_sequence_length-df.shape[0] if axis == 0 else df.shape[0], df.shape[1] if columns is None else len(columns)), dtype=dtype)
#         padding.fill(0.)
#         if axis == 0:
#             padding = pd.DataFrame(padding, columns=df.columns.copy())
#         else:
#             padding = pd.DataFrame(padding, columns=columns, index=df.index.copy())
#         if axis == 0 and padding.shape[0] == df.shape[0]:
#             padded = padding
#         else:
#             padded = pd.concat([df, padding], ignore_index=False, axis=axis)
#         return padded

# def drop_nan(df, in_features, out_features, log):
#     features_in_dataset = [f for f in in_features if f in df]
#     missing_features = list(set(in_features) - set(features_in_dataset))
#     if len(missing_features) > 0:
#         # input_frame = pad(input_frame, 1, missing_features)
#         save_logs(log, "ERROR", f"Features are missing: {missing_features}")
#         return None

#     return df

# def fill_nan(df, in_features, out_features, expected_sequence_length, log):
#     features_in_dataset = [f for f in in_features if f in df]
#     missing_features = list(set(in_features) - set(features_in_dataset))
#     if len(missing_features) > 0:
#         # input_frame = pad(input_frame, 1, missing_features)
#         # print(f"Trial is missing features {log[1]}")
#         save_logs(log, "ERROR", f"Features are missing: {missing_features}")
#         return None
    
#     if df.shape[0] < expected_sequence_length:
#         missing_rows = expected_sequence_length - df.shape[0]
#         missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=np.float64)
#         missing_rows = pd.DataFrame(missing_rows, columns=df.columns)
#         df = pd.concat(df, missing_rows, axis=0)

#     nan_index = df[features_in_dataset].isnull()
#     nan_frames = []
#     nan_cols = []
#     if np.any(nan_index):
#         nan_frames = df.index[np.any(nan_index, axis=1)]
#         nan_cols = df[features_in_dataset].columns[nan_index.any()].tolist()
#         df.loc[:, features_in_dataset] = df[features_in_dataset].ffill(axis=0, inplace=False).values
#         save_logs(log, "WARNING", f"Fill Forward Performed - Filled Frames: {nan_frames}, Filled Columns: {nan_cols}")

#     # if np.any(filtered_dataframe[features_in_dataset].isnull().values):
#     #     filtered_dataframe.loc[:, features_in_dataset] = filtered_dataframe[features_in_dataset].bfill(axis=0, inplace=False)
#     if np.any(df[features_in_dataset].isnull().values):
#         print(f"Unable to fill missing data {log[1]}")
#         # filtered_dataframe.loc[:, features_in_dataset] = filtered_dataframe[features_in_dataset].fillna(0., inplace=False)
#         save_logs(log, "ERROR", "Unable to fill data as too much is missing")
#         return None
#     # If we are batching we want data to be padded to the same length, e.g. all sequences in the batch must have the same length
    
#     return df

def hyperparam_grid_search(model_arch, batch_size, expected_sequence_length, input_features, output_features, hyperparam_grid, make_model, dataset_args, checkpoint_dir, nan_strategy, get_features, plot_stats, cache: OrderedDict, epsilon=5e-3):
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
                    dataset = PointingDatasetBuilder(
                        dataset_args.training_data_dir, 
                        dataset_args.annotations_file, 
                        cache,
                        lambda df, trial_key: nan_strategy(df, hp, output_features, log=(gap_filling_log_file, trial_key)),
                        lambda df, trial_key: get_features(df, hp["input_features"], output_features, expected_sequence_length, log=(feature_processing_log_file, trial_key)), 
                        hp.get("predicted_frames", -1), 
                        hp.get("window_size", -1),
                        dataset_args.cache_limit
                    )
                    if dataset_args.resample:
                        print(f"    | Resampling dataset by factor of: {dataset_args.resample}.")
                        dataset = dataset.resample(dataset_args.resample)
                    print(f"    | Building Dataset with new parameters.")
                    dataset = dataset.build()
                else:
                    print(f"    | Reusing dataset as no relevant parameters adjusted.")
                previous_hp = {**hp}

                # grab half the dataset, ensuring we keep trials which belong to important / undersampled gestures, then perform leave p out cross validation (creating folds of train-validate data wherein a subset of participants and targets are omitted).
                
                print(f"    | Splitting Dataset for Cross Validation.")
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
                    classes = ["NULL", "START", "HOLD"]
                    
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
                            p_bar.advance(t_task)
                        plot_stats({"Outstretched": outstretched_eval, "Proximal": proximal_eval, "HipFire": hipfire_eval}, classes, None, None, model_tuning_dir, grid_name)
                    hyperparams = {k: v for k, v in hp.items()}
                    feature_file = join(checkpoint_dir, f"{grid_name}.json")
                    with open(feature_file, 'w') as hpf:
                        json.dump(hyperparams, hpf)
            # except Exception as e:
            #     print(f"    | Failed to process current hyperparameters due to {e}")
        return hyperparams, optimal_model

    # meta_params
    epoch_count = 10
    hyperparams = {}
    default_hyperparams = {}
    
    if "POINTING_PHASE" in output_features:
        # loss weighted based on distribution of frames for each pointing phase (majority of data is NULL phase)
        loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array([0.4717283951, 1, 1.2], dtype=np.float32), device='cuda'))
        default_hyperparams["output_channels"] = 3
    else:
        # loss weighted based on distribution of frames for pointing vs non-pointing (majority of data is NULL and START phase)
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array([7], dtype=np.float32), device='cuda'))
        default_hyperparams["output_channels"] = len(output_features)
    
    feature_size = len(input_features)
    input_feature_grid = get_feature_subsets([feature_size, *prng.choice(np.arange(feature_size//2, feature_size-2), size=6, replace=False).tolist()], 4)
    if model_arch == "LSTM":
        ## LSTM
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
            "window_overlap": sorted(prng.choice(np.arange(10 // dataset_args.resample if dataset_args.resample is not None else 20, 50 // dataset_args.resample if dataset_args.resample is not None else 100, dtype=int), size=8, replace=False).tolist(), reverse=True),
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

