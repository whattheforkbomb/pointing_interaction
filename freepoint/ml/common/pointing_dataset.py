## Data
import json
import itertools
from os import listdir
from os.path import isfile, isdir, join, dirname
from pathlib import Path
from typing import Any, Callable
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from collections import OrderedDict
import traceback
from rich.progress import Progress

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

## ML
import torch
from torch.utils.data import Dataset
# from torchvision.transforms import Compose, ToTensor
# from torch.utils 
# from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

def pad_leading(df, expected_sequence_length, dtype=np.float32, log=None):
    missing_rows = expected_sequence_length - df.shape[0]
    if expected_sequence_length < df.shape[0]:
        print(f"Somehow ended-up with a dataframe rows ({df.shape[0]}) exceeding the expected length ({expected_sequence_length})")
    if missing_rows == 0:
        return df
    new_first_idx = -missing_rows
    missing_index = np.array([new_first_idx+i for i in range(missing_rows)], dtype=int)
    missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=dtype)
    missing_rows = pd.DataFrame(missing_rows, columns=df.columns, index=missing_index)
    padded_df = pd.concat([missing_rows, df], axis=0)
    # print(f"Performed leading padding: {padded_df.index[0:5]}, {new_first_idx}, {df.shape[0]}, {expected_sequence_length}, {padded_df.shape[0]}")
    # print(f"Trying to get the frame: {new_first_idx} - {padded_df.loc[new_first_idx]}")
    if log is not None and log[0] is not None:
        with open(log[0], 'a') as log_file:
            log_file.write(f"{log[1]} - Attempting to pad leading frames ({missing_rows.shape}, {missing_rows.dtypes}) as gesture close to trial start. missing: {new_first_idx} | shapes: {df.shape} -> {expected_sequence_length} -> {padded_df.shape} = {padded_df.index}\n")
    return padded_df

class PointingDataset(Dataset):
    def __init__(self, data: list, gap_filling: Callable[[pd.DataFrame, str, dict[str,int]], pd.DataFrame | None], 
                 feature_extractor: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray, np.ndarray] | None], 
                 predicted_frames: int = -1, cache_limit: int = 1024, loaded_data_frames = OrderedDict(), 
                 flatten_sequences = False, resample = 1
    ):
        self.data = data
        self.loaded_data_frames = loaded_data_frames
        self.feature_extractor = feature_extractor
        self.gap_filling = gap_filling
        self.predicted_frames = predicted_frames
        self.cache_limit = cache_limit
        self.flatten_sequences = flatten_sequences
        self.frame_length_ms = 10 * resample

    @staticmethod
    def lno_test_train_trial_split(trials: dict, test_ratio: float, nesting_extractor: Callable[[dict[str, Any]], str], lnocv_field_extractor: Callable[[dict[str, Any]], str]):
        random_state_seed = 628318
        prng = np.random.RandomState(random_state_seed)
        nests = {}

        training_trials = {}
        validate_trials = {}
        test_trials = {}
        # go through the trials and place into the appropriate dataset group and nested within that the lnocv_field group
        for key, (fpath, annotations) in trials.items():
            nesting_field = nesting_extractor(annotations)
            field_key = lnocv_field_extractor(annotations)

            if nesting_field not in nests:
                nests[nesting_field] = set()
            
            nests[nesting_field].add(field_key)
        
        nested_trial_keys = [] # for logging

        test_trial_keys = set()
        validate_trial_keys = set()
        print("Splitting Dataset into train, validate and test subsets")
        for k in nests.keys():
            k_options = sorted(list(nests[k])) # order for reproducibility
            k_count = len(k_options)
            print(f"  | {k} Dataset has {k_count} participants")
            print(f"    | Taking {round(test_ratio * k_count)} participants for testing")
            # This assumes at least three participants are present.
            # Given 10 participants, we can expect a 5 (train), 2 (validate), 3 (test) split, where the final model will be trained with a 7:3 split (adding the train an validate participants)
            
            # Take test_ratio% of participants from the current dataset to be used in testing
            k_test_size = np.max((1, round(k_count * test_ratio)))
            k_samples = np.arange(k_count)
            k_test_samples = prng.choice(k_samples, k_test_size, replace=False)
            test_fields = [k_options[i] for i in k_test_samples]
            test_trial_keys.update(test_fields)

            # From the remaining participants, take another test_ratio% of participants for validation
            train_validate_k_count = k_count - k_test_size
            print(f"    | Taking {round(test_ratio * train_validate_k_count)} participants for validation")
            k_validate_size = np.max((1, round(train_validate_k_count * test_ratio)))
            k_samples = k_samples[~np.isin(k_samples, k_test_samples)] # remove participants used in the test set
            k_validate_samples = prng.choice(k_samples, k_validate_size, replace=False)
            validate_fields = [k_options[i] for i in k_validate_samples]
            validate_trial_keys.update(validate_fields)

            nested_trial_keys.append(f"{k} | Train: (N={k_count-(k_test_size + k_validate_size)}), Validate: (N={k_validate_size} - {', '.join(validate_fields)}), Test: (N={k_test_size} - {', '.join(test_fields)})")
        
        dataset_breakdown = {"TRAIN": {}, "VALIDATE": {}, "TEST": {}}
        for key, (fpath, annotations) in trials.items():
            field_key = lnocv_field_extractor(annotations)
            nesting_field = nesting_extractor(annotations)
            if field_key in test_trial_keys:
                test_trials[key] = (fpath, annotations)
                if nesting_field not in dataset_breakdown["TEST"]:
                    dataset_breakdown["TEST"][nesting_field] = 0
                dataset_breakdown["TEST"][nesting_field] = dataset_breakdown["TEST"][nesting_field] + 1
            elif field_key in validate_trial_keys:
                validate_trials[key] = (fpath, annotations)
                if nesting_field not in dataset_breakdown["VALIDATE"]:
                    dataset_breakdown["VALIDATE"][nesting_field] = 0
                dataset_breakdown["VALIDATE"][nesting_field] = dataset_breakdown["VALIDATE"][nesting_field] + 1
            else:
                training_trials[key] = (fpath, annotations)
                if nesting_field not in dataset_breakdown["TRAIN"]:
                    dataset_breakdown["TRAIN"][nesting_field] = 0
                dataset_breakdown["TRAIN"][nesting_field] = dataset_breakdown["TRAIN"][nesting_field] + 1
        nested_trial_keys.append(f"Breakdown - {dataset_breakdown}")
        return training_trials, validate_trials, test_trials, nested_trial_keys

    # def stratified_ratio_dataset_split(self, ratio, stratification_field_extractors, folds=1, truncation=None, sample_indices=None):
    #     def get_stratification_fields(sample):
    #         strat = []
    #         for sfe in stratification_field_extractors:
    #             strat.append(sfe(sample))
    #         return "_".join(strat)
        
    #     def map_fields(mapping, train_test_indices):
    #         for train_indices, test_indices in train_test_indices:
    #             yield mapping[train_indices],  mapping[test_indices]

    #     def truncate_data(prng: np.random.RandomState, data_indices):
    #         dataset_size = data_indices.shape[0]
    #         truncated_indices = np.zeros_like(data_indices, dtype=np.bool)
    #         for sample_idx in range(data_indices.shape[0]):
    #             truncated_indices[sample_idx] = truncation[1](self.data[sample_idx][-1])
            
    #         truncated_size = np.sum(truncated_indices)
    #         expected_truncated_size = int(dataset_size * truncation[0])
    #         if truncated_size < expected_truncated_size:
    #             additional_samples = prng.choice(data_indices[~truncated_indices], expected_truncated_size - truncated_size, replace=False)
    #             for idx in additional_samples:
    #                 truncated_indices[idx] = True
    #             truncated_size = np.sum(truncated_indices)
    #             print(f"    | Dataset truncated to {truncated_size} ({(truncated_size/dataset_size)*100:.2f}%) samples.")
    #         else:
    #             print(f"    | Minimum required samples ({truncated_size}) exceeds expected truncated sample count ({expected_truncated_size}), skipping additional truncation...")

    #         return data_indices[truncated_indices]
        
    #     random_state_seed = 628318
    #     prng = np.random.RandomState(random_state_seed)
    #     if sample_indices is None:
    #         sample_indices = np.arange(len(self.data))
    #     if truncation is not None:
    #         sample_indices = truncate_data(prng, sample_indices)
    #     stratified_train_validation_split = StratifiedShuffleSplit(folds, train_size=ratio, random_state=random_state_seed)
    #     train_test_generator = map_fields(sample_indices, stratified_train_validation_split.split(sample_indices, np.array([get_stratification_fields(self.data[i][-1]) for i in sample_indices])))

    #     return train_test_generator

    # # want to split data to ensure equal ratio of given class between train and test sets.
    # def train_test_split(self, train_ratio, stratification_field_extractors, folds=1, truncation=None):
    #     train_test_generator = self.stratified_ratio_dataset_split(train_ratio, stratification_field_extractors, folds=folds, truncation=truncation)

    #     return train_test_generator

    # def train_validate_test_split(self, train_ratio, validation_ratio, stratification_field_extractors, folds=1, truncation=None):
    #     train_indices, test_indices = next(self.stratified_ratio_dataset_split(train_ratio, stratification_field_extractors, truncation=truncation))

    #     train_indices, validate_indices = next(self.stratified_ratio_dataset_split(validation_ratio, stratification_field_extractors, truncation=truncation, sample_indices=train_indices))

    #     return (train_indices, validate_indices, test_indices)

    def nested_leavepout_split(self, folds: int, subset_extractor: Callable[[dict[str, Any]], str], lpocv_group_extractor: Callable[[dict[str, Any]], str], stratified_truncation: None|tuple[float, Callable[[dict[str, Any]], str]] = None, log_file=None, p_bar:Progress|None=None):
        prng = np.random.RandomState(628318)

        dataset_groups = {}
        stratification_groups = {}
        subset_fold_sizes = {}
        sample_indices = np.array(range(len(self.data)))
        stratification_ratio, stratification_key_extractor = (None, None) if stratified_truncation is None else stratified_truncation

        if stratified_truncation is not None:
            stratification_msg = f"Will truncate data to {stratification_ratio*100:.2%}% of total size, using stratification"
            if log_file is not None and isfile(log_file):
                with open(log_file, 'a') as lf:
                    lf.write(f"{stratification_msg}\n")
            else:
                print(stratification_msg)

        # TODO:
        # 1 - Identify trial groups and datasets
        # 2 - loop over dataset samples
        #   - generate Leave P Out Folds for participant and behaviour

        # go through the trials and place into the appropriate subset and group
        s_task = None
        if p_bar is not None:
            s_task = p_bar.add_task("Getting Sample Groups", total=sample_indices.shape[0])
        for sample_idx in sample_indices:
            sample_annotations = self.data[sample_idx][-1]
            subset_key = subset_extractor(sample_annotations)
            group_key = lpocv_group_extractor(sample_annotations)

            if subset_key not in dataset_groups:
                dataset_groups[subset_key] = {}
                subset_fold_sizes[subset_key] = set()
                if stratification_ratio is not None:
                    stratification_groups[subset_key] = {}
            
            dataset_groups[subset_key][group_key] = dataset_groups[subset_key].get(group_key, []) + [sample_idx]
            subset_fold_sizes[subset_key].add(group_key)
            if subset_key in stratification_groups:
                if group_key not in stratification_groups[subset_key]:
                    stratification_groups[subset_key][group_key] = {}
                sk = stratification_key_extractor(sample_annotations)
                stratification_groups[subset_key][group_key][sk] = stratification_groups[subset_key][group_key].get(sk, []) + [sample_idx]
            if s_task is not None:
                p_bar.advance(s_task)
        if s_task is not None:
            p_bar.remove_task(s_task)
        
        subset_fold_sizes = {
            k: (len(v) // folds, sorted(list(v))) for k, v in subset_fold_sizes.items()
        }
        train_validate_folds = [
            None for _ in range(folds)
        ]

        # For each subset, infer the folds
        g_task = None
        f_task = None
        if p_bar is not None:
            g_task = p_bar.add_task("Processing Data Groups", total=len(dataset_groups))
            f_task = p_bar.add_task("Creating Folds", total=None)
        for nested_key, subset_grouped_samples in dataset_groups.items():
            fold_len, remaining_subset_keys = subset_fold_sizes[nested_key]
            stratification_group = stratification_groups.get(nested_key, {})

            for g in subset_grouped_samples.keys():
                subset_grouped_samples[g] = np.array(subset_grouped_samples[g])
                if g in stratification_group:
                    for sk in stratification_group[g].keys():
                        stratification_group[g][sk] = np.array(stratification_group[g][sk])

            # for each fold, select a unique number of groups
            if f_task is not None:
                p_bar.reset(f_task, total=folds)
            for fold_idx in range(folds):
                fold_validation_keys = set()
                remaining_keys_list = list(remaining_subset_keys)
                remaining_keys_count = len(remaining_keys_list)
                fold_group_key_indices = prng.choice(np.arange(remaining_keys_count), np.min([fold_len, remaining_keys_count]), replace=False).tolist()
                
                # select chosen groups and remove from remaining
                for group_key_index in fold_group_key_indices:
                    group_key = remaining_keys_list[group_key_index]
                    remaining_subset_keys.remove(group_key)
                    fold_validation_keys.add(group_key)

                # get the samples for the current fold for th current subset
                validate_samples = []
                train_samples = []
                for group_key in subset_grouped_samples.keys():
                    if group_key in stratification_group:
                        truncation_msg = f"     | Truncating {nested_key} - {group_key} - {subset_grouped_samples[group_key].shape[0]} by {stratification_ratio*100:.2f}% - {set(stratification_group[group_key].keys())}"
                        if log_file is not None and isfile(log_file):
                            with open(log_file, 'a') as lf:
                                lf.write(f"{truncation_msg}\n")
                        else:
                            print(truncation_msg)
                        sample_indices = []
                        for sf_key, s_indices in stratification_group[group_key].items():
                            sk_samples = prng.choice(s_indices, np.max((1, int(s_indices.shape[0]*stratification_ratio))), replace=False)
                            sample_indices.append(sk_samples)
                        sample_indices = np.concatenate(sample_indices)
                    else:
                        sample_indices = subset_grouped_samples[group_key]

                    if group_key in fold_validation_keys:
                        validate_samples.append(sample_indices)
                    else:
                        train_samples.append(sample_indices)
                
                # add to the folds
                train_samples    = np.concatenate(train_samples)
                validate_samples = np.concatenate(validate_samples)

                if train_validate_folds[fold_idx] is None:
                    train_validate_folds[fold_idx] = (train_samples, validate_samples, list(fold_validation_keys))
                else:
                    train_validate_folds[fold_idx] = (
                        np.concatenate([train_validate_folds[fold_idx][0], train_samples]),
                        np.concatenate([train_validate_folds[fold_idx][1], validate_samples]),
                        train_validate_folds[fold_idx][2] + list(fold_validation_keys)
                    )
                if f_task is not None:
                    p_bar.advance(f_task)
            if g_task is not None:
                p_bar.advance(g_task)

        for t, v, k in train_validate_folds:
            fold_total = t.shape[0] + v.shape[0]
            fold_msg = f"    | LPOCV sizes - Fold: {fold_total}, Train: {t.shape[0]}, Validate: {v.shape[0]} ({(v.shape[0] / (fold_total))*100:.2f}%), Validate Groups: {len(k)} ({k})"
            if log_file is not None and isfile(log_file):
                with open(log_file, 'a') as lf:
                    lf.write(f"{fold_msg}\n")
            else:
                print(fold_msg)

        return train_validate_folds

    '''
        Leave N Out Cross Validation

        For typical Leave One Out Cross Validation you need to provide some aspect of the data you wish to exclude from training, such as a participant, target, condition, etc... We are training a model on data across 3 different datasets. If we were to remove targets or participants alone, we could unbalance the data in the training and validation sets, but explicitly intending to do so, e.g. removing participants only from one study.
        This function looks to allow for leave one/n out fold creation, but ensuring the same aspect/s is removed for each dataset (e.g. 1 participant from each dataset).
    '''
    def nested_lnocv_split_dataset(self, folds: int, nesting_extractor: Callable[[dict[str, Any]], str], lnocv_field_extractor: Callable[[dict[str, Any]], str], stratified_truncation: None|tuple[float, Callable[[dict[str, Any]], str]] = None):
        prng = np.random.RandomState(628318)

        dataset_groups = {}
        nested_fold_sizes = {}
        sample_indices = np.array(range(len(self.data)))

        def generate_folds(samples: dict[str, dict[str, list[int]]], fields: dict[str, tuple[int, set[str]]]):
            train_validate_folds = []

            if stratified_truncation is not None:
                stratification_ratio, stratification_field_extractor = stratified_truncation
                print(f"    | Will perform Stratified Truncation ({stratification_ratio*100:.2f}%), retaining ~{int(sample_indices.shape[0]*stratification_ratio)} per fold")

            validate_keys = {k: [] for k in samples.keys()}

            for fold_idx in range(folds):
                fold_train = []
                fold_validate = []
                fold_validate_keys = set()
                for k in samples.keys():
                    fold_field_count, field_keys = fields[k]
                    field_keys_list = list(field_keys)

                    # for current fold, identify field keys we want in the validation set
                    validation_field_keys = set()
                    
                    fold_field_key_indices = prng.choice(np.arange(len(field_keys)), np.min([fold_field_count, len(field_keys)]), replace=False).tolist()

                    for field_key_index in fold_field_key_indices:
                        field_key = field_keys_list[field_key_index]
                        field_keys.remove(field_key)
                        validation_field_keys.add(field_key)
                    
                    validate_samples = []
                    train_samples = []

                    for field_key, indices in samples[k].items():
                        stratified_indices = indices

                        # We want to maintain the ratio of behaviours if we want to reduce the dataset size
                        # Ideally this would be done before generating the windows, but due to windows being dropped for invalid data, we want to perform this after the window generation to ensure a balanced stratification.
                        if stratified_truncation is not None:
                            stratification_groups = {}
                            stratified_indices = []

                            # Determine the behaviours for the given trials
                            for s_idx in indices:
                                s_group = stratification_field_extractor(self.data[s_idx][-1])
                                if s_group not in stratification_groups:
                                    stratification_groups[s_group] = []
                                stratification_groups[s_group].append(s_idx)
                            
                            # include the same percentage of trials for each behaviour in the samples used for the train-validate split
                            for sf, s_indices in stratification_groups.items():
                                stratified_indices.extend(prng.choice(s_indices, np.max((1, int(len(s_indices)*stratification_ratio))), replace=False))

                        if field_key in validation_field_keys:
                            validate_samples.append(stratified_indices)
                        else:
                            train_samples.append(stratified_indices)
                    validate_samples = np.concatenate(validate_samples)
                    train_samples = np.concatenate(train_samples)

                    fold_train.append(train_samples)
                    fold_validate.append(validate_samples)

                fold_train = np.concatenate(fold_train)
                fold_validate = np.concatenate(fold_validate)
                fold_validate_keys |= validation_field_keys

                fold_total = fold_train.shape[0]+fold_validate.shape[0]
                print(f"    | LNOCV sizes - Train: {fold_train.shape[0]}, Validate: {fold_validate.shape[0]} ({(fold_validate.shape[0] / (fold_total))*100:.2f}%) - {fold_total} total trials with the fold (~{(fold_total/sample_indices.shape[0])*100:.2f}%)")
                train_validate_folds.append((fold_train, fold_validate, fold_validate_keys))
            return train_validate_folds

        # go through the trials and place into the appropriate dataset group and nested within that the lnocv_field group
        for sample_idx in sample_indices:
            sample_annotations = self.data[sample_idx][-1]
            nesting_field = nesting_extractor(sample_annotations)
            field_key = lnocv_field_extractor(sample_annotations)

            if nesting_field not in dataset_groups:
                dataset_groups[nesting_field] = {}
                nested_fold_sizes[nesting_field] = set()
            
            dataset_groups[nesting_field][field_key] = dataset_groups[nesting_field].get(field_key, []) + [sample_idx]
            nested_fold_sizes[nesting_field].add(field_key)
        
        nested_fold_sizes = {
            k: (len(v) // folds, sorted(list(v))) for k, v in nested_fold_sizes.items()
        }

        # once we have the groups, generate the folds, such that we have the same ratio of groups per dataset
        train_validate_folds = generate_folds(dataset_groups, nested_fold_sizes)
        return train_validate_folds

    def __len__(self):
        # need to return the length of the dataset
        return len(self.data)

    def __getitem__(self, idx):
        # Return data (columns containing input) and label/s (for last frame or full batch?)

        # print(idx)
        sample_key, file_path, window, annotations = self.data[idx]

        trial_frame_count = annotations[PointingDatasetBuilder.FRAME_COUNT]
        # check if already loaded dataframe:
        if sample_key in self.loaded_data_frames:
            sample_dataframe = self.loaded_data_frames[sample_key]
        else:
            sample_dataframe = pd.read_csv(file_path, index_col=0)

            if self.gap_filling is not None:
                phase_frame_indices = {
                    PointingDatasetBuilder.FIRST_GESTURE_FRAME: annotations[PointingDatasetBuilder.FIRST_GESTURE_FRAME],
                    PointingDatasetBuilder.FIRST_HOLD_FRAME: annotations[PointingDatasetBuilder.FIRST_HOLD_FRAME],
                }
                sample_dataframe, _ = self.gap_filling(sample_dataframe, sample_key, phase_frame_indices)
                if sample_dataframe is None:
                    return None, None, None, None
            
            # It's possible that we need to add more padding to the front if there weren't enough frames to fill the not_predicted frame range

            self.loaded_data_frames[sample_key] = sample_dataframe

            if len(self.loaded_data_frames) > self.cache_limit:
                self.loaded_data_frames.popitem(False)
        
        first_frame_idx = window[0]
        if first_frame_idx < 0 and first_frame_idx not in sample_dataframe.index:
            print(f"Performing leading padding: {window[(window[:]<0)]}")
            sample_dataframe = pad_leading(sample_dataframe, trial_frame_count-first_frame_idx)
            self.loaded_data_frames[sample_key] = sample_dataframe

        features, labels, seq_length, prediction_start = self.feature_extractor(sample_dataframe.loc[window, :], sample_key)

        # print(features.shape, labels.shape, seq_length)

        # if self.predicted_frames > 0:
        #     labels = labels[-
        # .predicted_frames:, :]

        # if len(labels.shape) == 1:
        #     labels = labels[np.newaxis]

        # Some data might be removed once loaded due to NaN values with no padding or imputing, as such we want to not try to extract those frames.
        # print(window.shape[0], window[-1], features.shape, labels.shape)
        # indices_greater_than_frame = np.argwhere(window >= features.shape[0])
        # if indices_greater_than_frame.shape[0] > 0:
        #     window_cap = indices_greater_than_frame[0]
        #     print("Limiting indices used as frames removed during feature extraction", window_cap)
        #     return (features[window[:window_cap], :], labels[window[:window_cap], :], annotations)
        if self.flatten_sequences:
            # print(f"Flattening - input: {features.shape}, labels: {labels.shape}")
            features = features.ravel()
            if len(labels.shape) > 1:
                labels = labels.ravel()
            # print(f"Flattened - input: {features.shape}, labels: {labels.shape}")
        annotations["FIRST_FRAME_IDX"] = first_frame_idx
        annotations["PREDICTION_START_IDX"] = prediction_start
        annotations["LAST_FRAME_IDX"] = window[-1]
        annotations["TRIAL_KEY"] = sample_key
        return (features, labels, seq_length, annotations)
        # return (features, labels, seq_length)

    @staticmethod
    def collate(data_tuple, expected_input_size, window_size=-1, predicted_size=-1, flattened=False):
        feature_tensors = []
        label_tensors = [] 
        seq_length_tensors = []
        annotations = []
        dropped_samples = []
        expected_input_size = window_size if window_size > 0 else expected_input_size
        expected_label_size = predicted_size if predicted_size > 0 else expected_input_size

        for f, l, s, a in data_tuple:
            input_valid = f is not None and ((f.shape[0] == expected_input_size and not flattened) or (flattened and f.ndim == 1))
            output_valid = l is not None and (l.shape[0] == expected_label_size)
            # print(input_valid, output_valid, f.shape[0], l.shape[0], expected_input_size, expected_label_size)
            if input_valid and output_valid:
                feature_tensors.append(torch.tensor(f, dtype=torch.float32))
                label_tensors.append(torch.tensor(l, dtype=torch.float32))
                seq_length_tensors.append(torch.tensor(s, dtype=torch.float32))
                annotations.append(a)
            else:
                dropped_samples.append(f"Invalid batch item found - input size: {f.shape} ((..., {expected_input_size}) expected), output size: {l.shape} ((..., {predicted_size}) expected) = input_valid: {input_valid}, output_valid: {output_valid} - {a}\n")
        if len(dropped_samples) > 0:
            print("\n".join(dropped_samples))
        return torch.stack(feature_tensors), torch.stack(label_tensors), torch.stack(seq_length_tensors), annotations, dropped_samples


class PointingDatasetBuilder():
    ## Metadata Keys
    FRAME_COUNT = "Total Frames"
    TARGET_INFO = "Target"
    BEHAVIOUR_INFO = "Behaviour"
    POINTING_HAND = "Gesture Hand"
    # DOMINANT_HAND = "Dominant Hand"
    HOLD_FRAMES = "Pointing Frames"
    FIRST_GESTURE_FRAME = "First Gesture Frame"
    FIRST_HOLD_FRAME = "First Hold Frame"
    LAST_HOLD_FRAME = "Last Hold Frame"
    LAST_GESTURE_FRAME = "Last Gesture Frame"
    CLUSTER = "CLUSTER"
    PARTICIPANT = "PARTICIPANT"
    ANNOTATIONS_FILE = "Annotations.json"
    DATASET_ID = "DATASET_ID"
    POINTING_BEHAVIOURS = set(["PROXIMAL", "OUTSTRETCHED", "HIPFIRE", "HIP_FIRE", "HIP-FIRE", "HIP FIRE"])

    ## Window restrictions
    HOLD_ONLY = "HOLD_ONLY"
    CONTAINS_HOLD = "CONTAINS_HOLD"
    PREDICT_HOLD = "PREDICT_HOLD"
    GESTURE_ONLY = "GESTURE_ONLY"
    CONTAINS_GESTURE = "CONTAINS_GESTURE"
    ANY_PHASE = "ANY_PHASE"

    @staticmethod
    def __fetchtrials__(data_dirs: list[str], limit: float = -1., restrictions: Callable[[str, dict[str, Any]], bool] | None = None):
        trials = {}
        prng = np.random.RandomState(123456)
        for data_dir in data_dirs:
            dataset_id = Path(dirname(data_dir)).stem
            if not isdir(data_dir):
                print(f"Unable to locate data directory: {data_dir}")
                continue
            
            annotations_file = join(dirname(data_dir), PointingDatasetBuilder.ANNOTATIONS_FILE)
            if not isfile(annotations_file):
                print(f"Unable to locate data annotations: {annotations_file}")
                continue

            data_annotations = None
            with open(annotations_file, 'r') as data_annotations_file:
                data_annotations = json.load(data_annotations_file)
            
            if data_annotations is None:
                continue

            trial_files = listdir(data_dir)
            participant_grouped_trials = {}
            for trial_key in trial_files:
                trial_annotations = data_annotations[trial_key]
                participant = trial_key.split('_')[0]
                if participant not in participant_grouped_trials:
                    participant_grouped_trials[participant] = []

                if restrictions is None or restrictions(trial_key, trial_annotations):
                    participant_grouped_trials[participant].append(trial_key)
                
            for p in participant_grouped_trials.keys():
                p_trials = participant_grouped_trials[p]
                trial_count = len(p_trials)

                if limit > 0:
                    p_trial_indices = prng.choice(np.arange(trial_count), int(trial_count*limit), replace=False)
                else:
                    p_trial_indices = np.arange(trial_count)
                
                for pt_idx in p_trial_indices:
                    trial_key = p_trials[pt_idx]
                    trial_annotations = data_annotations[trial_key]
                    trials[trial_key] = (join(data_dir, trial_key), trial_annotations | {PointingDatasetBuilder.CLUSTER: trial_annotations[PointingDatasetBuilder.TARGET_INFO][0:2], PointingDatasetBuilder.PARTICIPANT: trial_key.split('_')[0], PointingDatasetBuilder.HOLD_FRAMES: [trial_annotations.get(PointingDatasetBuilder.FIRST_HOLD_FRAME, 0), trial_annotations.get(PointingDatasetBuilder.LAST_HOLD_FRAME, 0)], PointingDatasetBuilder.DATASET_ID: dataset_id})

        return trials if len(trials) > 0 else None
    
    @staticmethod
    def parallel_sliding_window_generation(trials, window_size, gap_filling: Callable[[pd.DataFrame, str, dict[str, int]], tuple[pd.DataFrame, dict[str, int]]] | None, allow_padded_trials: bool, feature_extractor: Callable[[pd.DataFrame, str], tuple[np.ndarray, np.ndarray, np.ndarray]], predicted_frames = -1, resample = 1, trial_cache = OrderedDict(), cache_limit: int = 0, frame_restrictions=ANY_PHASE, overlapping: bool = False, omit_nearby_windows: bool = True, progress=None, workers=16, log_file=None):
        
        step_size = -1 if window_size == -1 else (window_size*resample)
        scaled_prediction_range = predicted_frames*resample if predicted_frames > 0 else predicted_frames
        not_predicted_frames = step_size - scaled_prediction_range if step_size > 1 and predicted_frames > 0 else -1
        window_msg = f"Generating windows using frames limited to: {frame_restrictions} - step_size: {step_size}, scaled_prediction_range: {scaled_prediction_range}, not_predicted: {not_predicted_frames}"
        print(window_msg)
        if log_file is not None and len(log_file) > 0:
            with open(log_file, 'a') as lf:
                lf.write(f"{window_msg}\n")

        def load_trial(trial, cache, cache_provided, completion_queue, step_size, scaled_prediction_range, not_predicted_frames):
            try:
                windows, removed_count, trial_key, trial_df, errors, warnings = get_sliding_window_indices(trial, cache, cache_provided, step_size, scaled_prediction_range, not_predicted_frames)
                completion_queue.put((windows, removed_count, trial, trial_df, errors, warnings))
            except Exception as e:
                completion_queue.put((None, -1, trial, None, [f"Error fetching windows for trial {trial[0]}: {str(traceback.format_exception(e))}"], []))

        def get_sliding_window_indices(trial, cache, cache_provided, step_size, scaled_prediction_range, not_predicted_frames):
            trial_key, (trial_file, trial_annotations) = trial
            sliding_windows = None
            removed_windows = 0
            errors = []
            warnings = []
            raw_df = None

            if cache_provided:
                if trial_key in cache:
                    raw_df = cache[trial_key]
                
            if raw_df is None:
                raw_df = pd.read_csv(trial_file)
                if raw_df is None:
                    errors.append(f"Unable to locate trial: {trial_key}")
                    return (sliding_windows, -1, trial_key, raw_df, errors, warnings)

            # If we remove frames (dropping NaN frames), we'll need to adjust the frames used for our window selection?
            phase_frame_indices = {
                PointingDatasetBuilder.FIRST_GESTURE_FRAME: trial_annotations[PointingDatasetBuilder.FIRST_GESTURE_FRAME],
                PointingDatasetBuilder.FIRST_HOLD_FRAME: trial_annotations[PointingDatasetBuilder.FIRST_HOLD_FRAME],
                PointingDatasetBuilder.LAST_GESTURE_FRAME: 
                    trial_annotations[PointingDatasetBuilder.LAST_HOLD_FRAME] if trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1] in PointingDatasetBuilder.POINTING_BEHAVIOURS 
                    else trial_annotations[PointingDatasetBuilder.LAST_GESTURE_FRAME],
                PointingDatasetBuilder.FRAME_COUNT: trial_annotations[PointingDatasetBuilder.FRAME_COUNT]
            }

            if gap_filling is not None:
                df, phase_frame_indices = gap_filling(raw_df, trial_key, phase_frame_indices)
                if df is None:
                    errors.append(f"Failed to gap_fill {trial_key}")
                    return (sliding_windows, -1, trial_key, raw_df, errors, warnings)
            else:
                df = raw_df

            first_pointing_frame = phase_frame_indices[PointingDatasetBuilder.FIRST_GESTURE_FRAME]
            first_hold_frame = phase_frame_indices[PointingDatasetBuilder.FIRST_HOLD_FRAME]
            last_gesture_frame = phase_frame_indices[PointingDatasetBuilder.LAST_GESTURE_FRAME]-1
            trial_frame_count = phase_frame_indices[PointingDatasetBuilder.FRAME_COUNT]

            # Due to the models needing to predict different things over different regions of the data, we need to be able to restrict the data used for the model.
            ## e.g. to recognise a pointing gesture, any frame may be useful, but for predicting where one is pointing, the predicted frames can only be hold-phases, since they're the only ones with valid labels.
            # print(f"Restricting Frames to: {frame_restrictions}")
            fallback_to_trial = False
            match frame_restrictions:
                # limit valid windows to those that only contain the gesture frames (where the start and end of the window are between the first pointing frame and last hold frame) - possibly will be unused
                case PointingDatasetBuilder.GESTURE_ONLY:
                    first_window_idx = first_pointing_frame
                    last_window_idx = last_gesture_frame
                    last_valid_frame = last_gesture_frame
                
                # limit valid windows to those that have frame within the start and end of the gesture - ideal for recognition, as want to reduce null data from rest for short pointing or gesture frames.
                case PointingDatasetBuilder.CONTAINS_GESTURE if window_size > 0:
                    first_window_idx = first_pointing_frame-not_predicted_frames
                    last_window_idx = last_gesture_frame+scaled_prediction_range
                    last_valid_frame = last_gesture_frame+scaled_prediction_range
                    
                    if scaled_prediction_range < 1:
                        first_window_idx = first_pointing_frame-step_size
                        last_window_idx = last_gesture_frame+scaled_prediction_range-1
                        last_valid_frame = last_gesture_frame+scaled_prediction_range
                        first_window_idx = np.max((first_window_idx, 0))

                    last_window_idx = np.min((last_window_idx, trial_frame_count-1))
                    last_valid_frame = np.min((last_valid_frame, trial_frame_count))
                    fallback_to_trial = True

                case PointingDatasetBuilder.CONTAINS_GESTURE if window_size < 1:
                    # if there is no window size try to limit the range to have no more NULL frames than 2 x pointing frames
                    gesture_length = last_gesture_frame-first_pointing_frame
                    first_window_idx = np.max((first_pointing_frame-gesture_length, 0))
                    last_window_idx = np.min((last_gesture_frame+gesture_length-1, trial_frame_count-1))
                    last_valid_frame = np.min((last_gesture_frame+gesture_length, trial_frame_count))
            
                # limit valid windows to those that have frame within the start and end of the hold phase - for LSTM, as no labels for start frames
                case PointingDatasetBuilder.HOLD_ONLY:
                    first_window_idx = first_hold_frame
                    last_window_idx = last_gesture_frame-1
                    last_valid_frame = last_gesture_frame
                    
                # limit valid windows to those that have at least one frame in the hold phase - possibly will be unused
                case PointingDatasetBuilder.CONTAINS_HOLD if window_size > 0: 
                    first_window_idx = first_hold_frame-step_size if not_predicted_frames < 0 else first_hold_frame-not_predicted_frames
                    last_window_idx = last_gesture_frame+scaled_prediction_range-1
                    last_valid_frame = last_gesture_frame
                    fallback_to_trial = True

                # limit valid windows to those which have the predicted frames all in the hold phase
                case PointingDatasetBuilder.PREDICT_HOLD:
                    first_window_idx = first_hold_frame if not_predicted_frames < 0 else first_hold_frame-not_predicted_frames
                    last_window_idx = last_gesture_frame+scaled_prediction_range
                    last_valid_frame = last_gesture_frame
                    
                case _:
                    first_window_idx = 0
                    last_window_idx = trial_frame_count-1
                    last_valid_frame = trial_frame_count-1
            
            # Restrict last valid frame to a valid frame index, data will be padded (tailing) upon feature extraction.
            if last_valid_frame >= trial_frame_count:
                last_valid_frame = trial_frame_count-1

            # If gesture starts near trial beginning, add padding (leading) to ensure can construct a window where the predict frames have valid indices
            # don't want to allow padding if those frames are also predicted, as don't want model to predict padded values.
            if first_window_idx < 0:
                if not_predicted_frames > 0 and allow_padded_trials:
                    # print(first_window_idx, trial_frame_count-first_window_idx)
                    df = pad_leading(df, trial_frame_count-first_window_idx, log=(None if log_file is not None and len(log_file) > 0 else log_file, trial_key))
                else:
                    first_window_idx = 0
            
            if last_window_idx >= trial_frame_count and not_predicted_frames < 0:
                last_window_idx = trial_frame_count-1
            
            length = (last_window_idx - first_window_idx)

            sample_range = np.arange(first_window_idx, last_window_idx)

            # if we aren't generating windows or resampling, skip generating sliding windows
            if (window_size == -1 and resample == 1):
                sw = sample_range[sample_range[:]<last_valid_frame]
                valid_indices = np.isin(sw, df.index)
                sw = sample_range[valid_indices]
                if sw.shape[0] > 0:
                    if feature_extractor(df.loc[sw, :], trial_key)[0] is not None:
                        sliding_windows = [(trial_key, trial_file, sw, trial_annotations)]
                    else:
                        removed_windows = -1
                else:
                    warnings.append(f"{trial_key} - Failed to extract valid frames - length: {length}, first frame: {first_window_idx}, meta: {phase_frame_indices}, last valid frame: {last_valid_frame}")
                    removed_windows = -1
                
                return (sliding_windows, removed_windows, trial_key, raw_df, errors, warnings)

            sliding_windows = []
            generated_windows = 0
            
            # if there is no window, we want to tke as many frames as we can from the trial, based on the resample rate.
            if step_size < 0:
                step_size = trial_frame_count // resample

            # If the gesture is shorter than the window size, use the whole trial
            if step_size > 0 and step_size < length and fallback_to_trial:
                first_window_idx = 0
                last_window_idx = trial_frame_count-1
                last_valid_frame = trial_frame_count-1
            sample_range = np.arange(first_window_idx, last_window_idx)

            # if the window length exceeds the valid frames
            if step_size > sample_range.shape[0]:
                # truncate the window if we will perform tailing padding
                if allow_padded_trials:
                    warnings.append(f"{trial_key} - Truncating window size ({step_size} -> {length}) as not enough valid frames for {frame_restrictions} given frame restriction")
                    step_size = sample_range.shape[0]
                # Skip trial if we do not enable padding
                else:
                    errors.append(f"{trial_key} - Trial does not contain enough data ({length}) for the given window size ({step_size})")
                    return (None, 1, trial_key, raw_df, errors, warnings)
            
            if sample_range.shape[0] < 1:
                errors.append(f"{trial_key} - Failed to generate a sample range from which to generate windows (no valid frames) - {first_window_idx} - {last_window_idx}")
                return (None, 1, trial_key, raw_df, errors, warnings)

            # print(f"Searching for windows ({step_size}) in possible frames ({sample_range.shape[0]})")
            # compute every possible sliding window over the data. Not efficient (stated in docs) but will generate all valid windows, of different step sizes, which we can then select from.

            # based on the sample rate, pick the windows where the frame frequency matches the sample rate (e.g. frames [0, 5, 10, ...], [1, 6, 11, ...], ... for a sample rate of 5)
            all_possible_sliding_windows = sliding_window_view(sample_range, step_size)

            for i in range(resample):
                sliding_step = step_size
                if overlapping and scaled_prediction_range > 0:
                    sliding_step = scaled_prediction_range
                resampled_windows = all_possible_sliding_windows[::sliding_step, i::resample]

                # drop half the frames
                omitted_windows = np.zeros(resampled_windows.shape[0], dtype=bool)
                if omit_nearby_windows and resampled_windows.shape[0] > resample:
                    omitted_windows[np.arange(i%2, resampled_windows.shape[0], 2)] = True

                for j in range(resampled_windows.shape[0]):
                    # filter nearby resampled windows if we have many per trial, unless it contains the gesture, namely the HOLD phase
                    sw = resampled_windows[j]
                    if omitted_windows[j] and not (sw[0] < first_hold_frame < sw[-1] or sw[0] < last_gesture_frame < sw[-1]):
                        warnings.append(f"{trial_key} - Skipping window {j} for resample {i} as nearby frames already sampled")
                        continue
                    # take window
                    window_len = sw.shape[0]
                    # we might generate windows that need padding (tailing), as such, we should ensure we trim them to a valid range.
                    sw = sw[sw[:]<last_valid_frame]
                    # we may have dropped NaN frames (either throughout the trial or frames that could not be filled), in which case we need to remove any indices that have been dropped
                    valid_indices = np.isin(sw, df.index)
                    # if first_window_idx < 0:
                    #     print(valid_indices, sw[:]<last_valid_frame, sw.shape[0], sw, df.index)
                    sw = sw[valid_indices]
                    generated_windows = generated_windows + 1
                    sw_len = sw.shape[0]
                    if sw.shape[0] > 0:
                        if sw_len == window_len or allow_padded_trials:
                            if feature_extractor(df.loc[sw,:], trial_key)[0] is not None:
                                sliding_windows.append((trial_key, trial_file, sw, trial_annotations | {"Resample": i}))
                        else:
                            warnings.append(f"{trial_key} - Sliding window is missing frames (Expect {window_len}, got {sw_len}) - sample: {j}, length: {length}, first frame: {first_window_idx}, meta: {phase_frame_indices}, last valid frame: {last_valid_frame}")
                    else:
                        warnings.append(f"{trial_key} - Failed to generate sliding window - sample: {j}, length: {length}, first frame: {first_window_idx}, meta: {phase_frame_indices}, last valid frame: {last_valid_frame}")
            
            if len(sliding_windows) < 1:
                print(f"{trial_key} - No windows found - length: {length}, first frame: {first_window_idx}, meta: {phase_frame_indices}")

            removed_windows = generated_windows - len(sliding_windows)
            if removed_windows == generated_windows:
                removed_windows = -1
            # if ("20.csv" in trial_key):
            #     print(valid_windows)
            return (sliding_windows, removed_windows, trial_key, raw_df, errors, warnings)

        completion_queue = Queue()
        generated_windows = []
        removed_windows = 0
        excluded_trials = 0
        excluded_breakdown = {}
        total_possible_trials = 0
        total_possible_windows = 0
        cache_provided = len(trial_cache) > 0
        dataset_breakdown = {}

        # Process the DataFrame in parallel using 16 threads
        print(f"Scheduling {len(trials)} trials for window generation")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(load_trial, trial, trial_cache, cache_provided, completion_queue, step_size, scaled_prediction_range, not_predicted_frames)
                for trial in trials
            ]
            # Monitor completion
            if progress is not None:
                r_task = progress.add_task(f"Creating Sample Windows From Trials", total=len(trials))
            print(f"Processing trial windows")
            for future in as_completed(futures):
                # print("Processing Future")
                while not completion_queue.empty():
                    # print("queue is not empty")
                    windows, removed_count, trial, trial_df, errors, warnings = completion_queue.get()
                    trial_key, (trial_path, trial_annotations) = trial
                    d_id = trial_annotations[PointingDatasetBuilder.DATASET_ID]
                    p_id = trial_annotations[PointingDatasetBuilder.PARTICIPANT]
                    b_id = trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1]

                    total_possible_trials = total_possible_trials + 1
                    # print(windows)
                    if windows is not None:
                        # print("not none")
                        if len(windows) > 0:
                            # print("we have more than one window")
                            generated_windows.extend(windows)
                            if trial_key not in trial_cache:
                                # print("adding to cache")
                                if trial_df is not None:
                                    trial_cache[trial_key] = trial_df
                                    if cache_limit > 0 and len(trial_cache) > cache_limit:
                                        trial_cache.popitem(False)
                            
                            if d_id not in dataset_breakdown:
                                dataset_breakdown[d_id] = {}
                            if p_id not in dataset_breakdown[d_id]:
                                dataset_breakdown[d_id][p_id] = {}
                            if b_id not in dataset_breakdown[d_id][p_id]:
                                dataset_breakdown[d_id][p_id][b_id] = 0
                            dataset_breakdown[d_id][p_id][b_id] = dataset_breakdown[d_id][p_id][b_id] + 1
                        else:
                            err = f"Generated 0 windows for: {trial_key}"
                            # print(err)
                            errors = [err] + errors
                            excluded_trials = excluded_trials + 1
                            if d_id not in excluded_breakdown:
                                excluded_breakdown[d_id] = {}
                            if p_id not in excluded_breakdown[d_id]:
                                excluded_breakdown[d_id][p_id] = {}
                            if b_id not in excluded_breakdown[d_id][p_id]:
                                excluded_breakdown[d_id][p_id][b_id] = 0
                            excluded_breakdown[d_id][p_id][b_id] = excluded_breakdown[d_id][p_id][b_id] + 1
                    else:
                        err = f"Failed to retrieve windows for: {trial_key}"
                        # print(err)
                        errors = [err] + errors
                    
                    if removed_count > 0:
                        removed_windows += removed_count
                    
                    if len(errors) > 0:
                        err_msg = "\n".join(errors)
                        if log_file is not None and len(log_file) > 0:
                            with open(log_file, 'a') as lf:
                                lf.write(f"{err_msg}\n")
                        elif log_file is None:
                            print(f'Errors: {err_msg}')

                    if len(warnings) > 0:
                        err_msg = "\n".join(warnings)
                        if log_file is not None and len(log_file) > 0:
                            with open(log_file, 'a') as lf:
                                lf.write(f"{err_msg}\n")
                        elif log_file is None:
                            print(f'Warnings: {err_msg}')
                                
                    if progress is not None:
                        progress.update(r_task, advance=1)
        total_possible_windows = len(generated_windows) + removed_windows
        if excluded_trials > 0:
            print(f"Have excluded {excluded_trials} trials from the provided {total_possible_trials}")
        if removed_windows > 0:
            print(f"Have dropped {removed_windows} sliding windows from the possible {total_possible_windows} windows")
        return generated_windows, dataset_breakdown, excluded_breakdown

    def __init__(self, data_directories: list[str], cache: OrderedDict, 
                 gap_filling: Callable[[pd.DataFrame, str, dict[str,int]], tuple[pd.DataFrame|None, dict[str,int]]], 
                 feature_extractor: Callable[[pd.DataFrame, str], tuple[np.ndarray, np.ndarray, np.ndarray]], 
                 predicted_frames: int = -1, window_size = 50, cache_limit = 1024, 
                 frame_restrictions=ANY_PHASE, sample_rate=1, limit=-1, flatten_sequences = False, allow_padded_trials = False,
                 overlapping = False, omit_nearby_windows = True, restrictions: Callable[[str, dict[str, Any]], bool] | None = None, trials = None):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.gap_filling = gap_filling
        self.predicted_frames = predicted_frames if predicted_frames > 0 else -1
        self.sample_rate = sample_rate
        self.overlapping = overlapping
        self.omit_nearby_windows = omit_nearby_windows
        self.windows = []
        self.feature_transformations = []
        self.window_size = window_size
        self.trials = trials if trials is not None else PointingDatasetBuilder.__fetchtrials__(data_directories, limit, restrictions)
        self.cache_limit = cache_limit
        self.cache = cache
        self.allow_padded_trials = allow_padded_trials
        self.frame_restrictions = frame_restrictions
        self.flatten_sequences = flatten_sequences
    
    def build(self, progress_bar=None, workers=8, log_file=None):
        self.windows, dataset_breakdown, excluded_breakdown = PointingDatasetBuilder.parallel_sliding_window_generation(
            self.trials.items(), self.window_size, self.gap_filling, predicted_frames=self.predicted_frames, resample=self.sample_rate,
            allow_padded_trials=self.allow_padded_trials, feature_extractor=self.feature_extractor, trial_cache=self.cache, 
            cache_limit=self.cache_limit, frame_restrictions=self.frame_restrictions, overlapping=self.overlapping, omit_nearby_windows=self.omit_nearby_windows, progress=progress_bar, 
            workers=workers, log_file=log_file
        )
        
        print(f"cache initialised: {len(self.cache)}")
        print(f"Generated {len(self.windows)} sliding windows for resample of {self.sample_rate}.")
        if len(self.cache) < 1:
            print("Failed to generate windows from trials")
            return None
        
        step_size = self.window_size * self.sample_rate if self.window_size > 0 else self.sample_rate
        print(f"First window frame count: {self.windows[0][2].shape}, step size = {step_size}\nFirst Window: {self.windows[0][2]}")

        return PointingDataset(self.windows, self.gap_filling, self.feature_extractor, self.predicted_frames, self.cache_limit, loaded_data_frames=self.cache, flatten_sequences=self.flatten_sequences, resample=self.sample_rate), dataset_breakdown, excluded_breakdown
