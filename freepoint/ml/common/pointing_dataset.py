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

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

## ML
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, ToTensor
# from torch.utils 
from sklearn.model_selection import StratifiedShuffleSplit

class PointingDataset(Dataset):
    def __init__(self, data: list, gap_filling: Callable[[pd.DataFrame, str, dict[str,int]], pd.DataFrame | None], 
                 feature_extractor: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray, np.ndarray] | None], 
                 predicted_frames: int = -1, cache_limit: int = 1024, loaded_data_frames = OrderedDict(), 
                 flatten_sequences = False
    ):
        self.data = data
        self.loaded_data_frames = loaded_data_frames
        self.feature_extractor = feature_extractor
        self.gap_filling = gap_filling
        self.predicted_frames = predicted_frames
        self.cache_limit = cache_limit
        self.flatten_sequences = flatten_sequences

    def stratified_ratio_dataset_split(self, ratio, stratification_field_extractors, folds=1, truncation=None, sample_indices=None):
        def get_stratification_fields(sample):
            strat = []
            for sfe in stratification_field_extractors:
                strat.append(sfe(sample))
            return "_".join(strat)
        
        def map_fields(mapping, train_test_indices):
            for train_indices, test_indices in train_test_indices:
                yield mapping[train_indices],  mapping[test_indices]

        def truncate_data(prng: np.random.RandomState, data_indices):
            dataset_size = data_indices.shape[0]
            truncated_indices = np.zeros_like(data_indices, dtype=np.bool)
            for sample_idx in range(data_indices.shape[0]):
                truncated_indices[sample_idx] = truncation[1](self.data[sample_idx][-1])
            
            truncated_size = np.sum(truncated_indices)
            expected_truncated_size = int(dataset_size * truncation[0])
            if truncated_size < expected_truncated_size:
                additional_samples = prng.choice(data_indices[~truncated_indices], expected_truncated_size - truncated_size, replace=False)
                for idx in additional_samples:
                    truncated_indices[idx] = True
                truncated_size = np.sum(truncated_indices)
                print(f"    | Dataset truncated to {truncated_size} ({(truncated_size/dataset_size)*100:.2f}%) samples.")
            else:
                print(f"    | Minimum required samples ({truncated_size}) exceeds expected truncated sample count ({expected_truncated_size}), skipping additional truncation...")

            return data_indices[truncated_indices]
        
        random_state_seed = 628318
        prng = np.random.RandomState(random_state_seed)
        if sample_indices is None:
            sample_indices = np.arange(len(self.data))
        if truncation is not None:
            sample_indices = truncate_data(prng, sample_indices)
        stratified_train_validation_split = StratifiedShuffleSplit(folds, train_size=ratio, random_state=random_state_seed)
        train_test_generator = map_fields(sample_indices, stratified_train_validation_split.split(sample_indices, np.array([get_stratification_fields(self.data[i][-1]) for i in sample_indices])))

        return train_test_generator

    # want to split data to ensure equal ratio of given class between train and test sets.
    def train_test_split(self, train_ratio, stratification_field_extractors, folds=1, truncation=None):
        train_test_generator = self.stratified_ratio_dataset_split(train_ratio, stratification_field_extractors, folds=folds, truncation=truncation)

        return train_test_generator

    def train_validate_test_split(self, train_ratio, validation_ratio, stratification_field_extractors, folds=2, truncation=None):
        train_indices, test_indices = next(self.stratified_ratio_dataset_split(train_ratio, stratification_field_extractors, truncation=truncation))

        train_validate_generator = self.stratified_ratio_dataset_split(validation_ratio, stratification_field_extractors, folds, truncation, sample_indices=train_indices)

        return (train_validate_generator, test_indices)
    
    def cv_split_dataset(self, folds, lpocv_field_extractors, truncate=None):
        def get_leavepout_fields(sample):
            strat = []
            for lfe in lpocv_field_extractors:
                strat.append(lfe(sample))
            return (strat, "_".join(strat))
        
        # go through all the samples, 
        # actively retain any samples that match the provided truncate pattern, if provided
        # track which groups samples belong to.
        def group_samples():
            grouped_samples = {}
            fields = []
            
            sample_indices = None
            if truncate is not None:
                sample_indices, _ = next(self.stratified_ratio_dataset_split(truncate[0], truncate[1]))
            else:
                sample_indices = np.array(range(len(self.data)))

            for sample_idx in sample_indices:
                field_keys, merged_field = get_leavepout_fields(self.data[sample_idx][-1])

                grouped_samples[merged_field] = grouped_samples.get(merged_field, []) + [sample_idx]

                for i, field in enumerate(field_keys):
                    if len(fields) < i+1:
                        fields.append([])
                    if field not in fields[i]:
                        fields[i].append(field)
            fields = [(len(f) // folds, f) for f in fields]

            return grouped_samples, sample_indices, fields
        
        def generate_folds(samples, sample_indices, fields):
            prng = np.random.RandomState(628318)
            train_validate_folds = []
            remaining_fields = [(subset_count, [f for f in group]) for subset_count, group in fields] # Deep copy
            for fold_idx in range(folds):
                # for current fold, identify field keys we want in the validation set
                merged_validation_field_keys = set()
                validation_field_keys = []
                for field_idx in range(len(remaining_fields)):
                    fold_field_count, field_keys = remaining_fields[field_idx]
                    fold_field_key_indices = prng.choice(np.arange(len(field_keys)), np.min([fold_field_count, len(field_keys)]), replace=False).tolist()
                    prefixes = [] if field_idx == 0 else [v for _, v in fields[:field_idx]]
                    suffixes = [v for _, v in fields[field_idx+1:]] if field_idx < len(fields)-1 else []

                    for key_idx, field_key_index in enumerate(fold_field_key_indices):
                        field_key = remaining_fields[field_idx][1].pop(field_key_index-key_idx)
                        merged_validation_field_keys = merged_validation_field_keys | set(["_".join(g) for g in itertools.product(*prefixes, [field_key], *suffixes)])                        
                        if len(validation_field_keys) < field_idx+1:
                            validation_field_keys.append(set([field_key]))
                        else:
                            validation_field_keys[field_idx].add(field_key)

                validate_samples = [indices for k, indices in samples.items() if k in merged_validation_field_keys]  
                validate_samples = np.concatenate(validate_samples)
                train_samples = sample_indices[~np.isin(sample_indices, validate_samples)]
                train_validate_folds.append((train_samples.copy(), validate_samples.copy(), validation_field_keys))
                print(f"    | LPOCV sizes - Train: {train_samples.shape[0]}, Validate: {validate_samples.shape[0]} ({(validate_samples.shape[0] / sample_indices.shape[0])*100:.2f}%)")

            return train_validate_folds

        # sort the samples into groups, with some early truncation of samples if required.
        grouped_samples, sample_indices, fields = group_samples()
        print(f"    | Getting LPOCV Folds: {fields}")
        # group the samples into folds.
        train_validate_folds = generate_folds(grouped_samples, sample_indices, fields)
        
        return train_validate_folds

    def __len__(self):
        # need to return the length of the dataset
        return len(self.data)

    def __getitem__(self, idx):
        # Return data (columns containing input) and label/s (for last frame or full batch?)

        # print(idx)
        sample_key, file_path, window, annotations = self.data[idx]

        # check if already loaded dataframe:
        if sample_key in self.loaded_data_frames:
            sample_dataframe = self.loaded_data_frames[sample_key]
        else:
            sample_dataframe = pd.read_csv(file_path, index_col=0)
            
            sample_dataframe, _ = self.gap_filling(sample_dataframe, sample_key, None)
            self.loaded_data_frames[sample_key] = sample_dataframe

            if len(self.loaded_data_frames) > self.cache_limit:
                self.loaded_data_frames.popitem(False)

        features, labels, seq_length = self.feature_extractor(sample_dataframe.loc[window, :], sample_key)

        # print(features.shape, labels.shape, seq_length)

        # if self.predicted_frames > 0:
        #     labels = labels[-self.predicted_frames:, :]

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
        return (features, labels, seq_length, annotations)
        # return (features, labels, seq_length)

    @staticmethod
    def collate(data_tuple):
        feature_tensors = []
        label_tensors = [] 
        seq_length_tensors = []
        annotations = []
        dropped_samples = []
        for f, l, s, a in data_tuple:
            if f is not None:
                feature_tensors.append(torch.tensor(f))
                label_tensors.append(torch.tensor(l))
                seq_length_tensors.append(torch.tensor(s))
                annotations.append(a)
            else:
                dropped_samples.append(a)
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
    POINTING_BEHAVIOURS = set(["PROXIMAL", "OUTSTRETCHED", "HIPFIRE"])

    ## Window restrictions
    HOLD_ONLY = "HOLD_ONLY"
    CONTAINS_HOLD = "CONTAINS_HOLD"
    PREDICT_HOLD = "PREDICT_HOLD"
    GESTURE_ONLY = "GESTURE_ONLY"
    CONTAINS_GESTURE = "CONTAINS_GESTURE"
    ANY_PHASE = "ANY_PHASE"

    @staticmethod
    def __fetchtrials__(data_dirs: list[str], limit: int = -1, exclude: Callable[[str, dict[str, Any]], bool] | None = None):
        trials = {}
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
            if limit > 0:
                trial_files = trial_files[0:limit]
            
            for trial_key in trial_files:
                include_trial = exclude is None or exclude(trial_key, data_annotations[trial_key])
                if include_trial:
                    trials[trial_key] = (join(data_dir, trial_key), data_annotations[trial_key] | {PointingDatasetBuilder.CLUSTER: data_annotations[trial_key][PointingDatasetBuilder.TARGET_INFO][0:2], PointingDatasetBuilder.PARTICIPANT: trial_key.split('_')[0], PointingDatasetBuilder.HOLD_FRAMES: [data_annotations[trial_key].get(PointingDatasetBuilder.FIRST_HOLD_FRAME, 0), data_annotations[trial_key].get(PointingDatasetBuilder.LAST_HOLD_FRAME, 0)], PointingDatasetBuilder.DATASET_ID: dataset_id})

        return trials if len(trials) > 0 else None
    
    @staticmethod
    def parallel_sliding_window_generation(trials, window_size, gap_filling: Callable[[pd.DataFrame, str], pd.DataFrame] | None, feature_extractor: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray, np.ndarray]], predicted_frames = -1, resample = 1, trial_cache = OrderedDict(), cache_limit: int = 0, frame_restrictions=ANY_PHASE, progress=None, workers=16):
        def load_trial(trial, cache, cache_provided, completion_queue):
            try:
                valid_windows, removed_windows, trial_key, raw_df, msg = get_sliding_window_indices(trial, cache, cache_provided, completion_queue)
                completion_queue.put((valid_windows, removed_windows, trial_key, raw_df, msg))
            except Exception as e:
                completion_queue.put((None, 0, trial, None, [f"Error fetching windows for trial {trial[0]}: {str(traceback.format_exception(e))}"]))
        
        def get_sliding_window_indices(trial, cache, cache_provided, completion_queue):
            trial_key, (trial_file, trial_annotations) = trial
            sliding_windows = None
            removed_windows = 0
            msg = []
            raw_df = None

            if cache_provided:
                if trial_key in cache:
                    raw_df = cache[trial_key]
                else:
                    msg.append(f"Cache Provided, but unable to locate trial: {trial_key}")
                
            if raw_df is None:
                raw_df = pd.read_csv(trial_file)
                if raw_df is None:
                    msg.append(f"Unable to locate trial: {trial_key}")
                    return (sliding_windows, removed_windows, trial_key, raw_df, msg)

            # If we remove frames (dropping NaN frames), we'll need to adjust the frames used for our window selection
            phase_frame_indices = {
                PointingDatasetBuilder.FIRST_GESTURE_FRAME: trial_annotations[PointingDatasetBuilder.FIRST_GESTURE_FRAME],
                PointingDatasetBuilder.FIRST_HOLD_FRAME: trial_annotations[PointingDatasetBuilder.FIRST_HOLD_FRAME],
                PointingDatasetBuilder.LAST_GESTURE_FRAME: trial_annotations[PointingDatasetBuilder.LAST_HOLD_FRAME] if trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1] in PointingDatasetBuilder.POINTING_BEHAVIOURS else trial_annotations[PointingDatasetBuilder.LAST_GESTURE_FRAME],
                PointingDatasetBuilder.FRAME_COUNT: trial_annotations[PointingDatasetBuilder.FRAME_COUNT]
            }
            if gap_filling is not None:
                df, phase_frame_indices = gap_filling(raw_df, trial_key, phase_frame_indices)
                if df is None:
                    msg.append(f"Failed to gap_fill {trial_key}")
                    return (sliding_windows, removed_windows, trial_key, raw_df, msg)
            else:
                df = raw_df

            first_pointing_frame = phase_frame_indices[PointingDatasetBuilder.FIRST_GESTURE_FRAME]
            first_hold_frame = phase_frame_indices[PointingDatasetBuilder.FIRST_HOLD_FRAME]
            last_gesture_frame = phase_frame_indices[PointingDatasetBuilder.LAST_GESTURE_FRAME]-1
            trial_frame_count = phase_frame_indices[PointingDatasetBuilder.FRAME_COUNT]

            # Due to the models needing to predict different things over different regions of the data, we need to be able to restrict the data used for the model.
            ## e.g. to recognise a pointing gesture, any frame may be useful, but for predicting where one is pointing, the predicted frames can only be hold-phases, since they're the only ones with valid labels.
            # print(f"Restricting Frames to: {frame_restrictions}")
            step_size = 1 if window_size == -1 else (window_size*resample)
            match frame_restrictions:
                # limit valid windows to those that only contain the gesture frames (where the start and end of the window are between the first pointing frame and last hold frame) - possibly will be unused
                case PointingDatasetBuilder.GESTURE_ONLY:
                    first_window_idx = first_pointing_frame
                    length = last_gesture_frame - first_window_idx
                
                # limit valid windows to those that have frame within the start and end of the gesture - ideal for recognition, as want to reduce null data from rest for short pointing or gesture frames.
                case PointingDatasetBuilder.CONTAINS_GESTURE if window_size > 0:
                    first_window_idx = np.max(((first_pointing_frame-step_size), 0))
                    length = np.min(((last_gesture_frame+step_size), trial_frame_count)) - first_window_idx
            
                # limit valid windows to those that have frame within the start and end of the hold phase - for LSTM, as no labels for start frames
                case PointingDatasetBuilder.HOLD_ONLY:
                    first_window_idx = first_hold_frame
                    length = last_gesture_frame - first_window_idx
                
                # limit valid windows to those that have at least one frame in the hold phase - possibly will be unused
                case PointingDatasetBuilder.CONTAINS_HOLD if window_size > 0: 
                    first_window_idx = np.max(((first_hold_frame-step_size), 0))
                    length = np.min(((last_gesture_frame+step_size), trial_frame_count)) - first_window_idx
                
                # limit valid windows to those which have the predicted frames all in the hold phase
                case PointingDatasetBuilder.PREDICT_HOLD:
                    first_window_idx = np.max(((first_hold_frame-predicted_frames), 0)) if predicted_frames > 0 else first_hold_frame
                    length = last_gesture_frame - first_window_idx
                    
                case _:
                    first_window_idx = 0
                    length = trial_frame_count
            
            sample_range = np.arange(length)+first_window_idx if frame_restrictions != PointingDatasetBuilder.ANY_PHASE else np.arange(length)
            # print(f"Valid frame range: {first_window_idx} - {length+first_window_idx} | window: {window_size}, predicted frames: {predicted_frames}, step: {step_size} - Annotations - First Gesture: {trial_annotations[PointingDatasetBuilder.FIRST_GESTURE_FRAME]}, First Hold: {trial_annotations[PointingDatasetBuilder.FIRST_HOLD_FRAME]}, Last Frame: {trial_annotations[PointingDatasetBuilder.LAST_HOLD_FRAME] if trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1] in PointingDatasetBuilder.POINTING_BEHAVIOURS else trial_annotations[PointingDatasetBuilder.LAST_GESTURE_FRAME]}\n{sample_range}")

            # if we aren't generating windows or resampling, skip generating sliding windows
            if (window_size == -1 and resample == 1):
                if feature_extractor(df[sample_range])[0] is not None:
                    sliding_windows = [(trial_key, trial_file, sample_range, trial_annotations)]
                else:
                    removed_windows = 1
                
                completion_queue.put((sliding_windows, removed_windows, trial_key, raw_df, msg))
                return

            sliding_windows = []
            if step_size > length:
                msg.append(f"[Warning] - Truncating window size ({step_size} -> {length}) as not enough valid frames for {frame_restrictions} given frame restriction - {trial_key}")
                step_size = length
            all_possible_sliding_windows = sliding_window_view(sample_range, step_size if window_size > 0 else length)
            for i in range(resample):
                sw = all_possible_sliding_windows[::step_size, i::resample]
                for j in range(sw.shape[0]):
                    sliding_windows.append(sw[j])
            
            valid_windows = [(trial_key, trial_file, w, trial_annotations) for w in sliding_windows if feature_extractor(df.loc[w,:], trial_key)[0] is not None]

            removed_windows = len(sliding_windows) - len(valid_windows)
            return (valid_windows, removed_windows, trial_key, raw_df, msg)

        completion_queue = Queue()
        generated_windows = []
        removed_windows = 0
        total_possible_windows = 0
        cache_provided = len(trial_cache) > 0

        # Process the DataFrame in parallel using 16 threads
        print(f"Scheduling {len(trials)} trials for window generation")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(load_trial, trial, trial_cache, cache_provided, completion_queue)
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
                    windows, removed_count, trial_key, trial, message = completion_queue.get()
                    if windows is not None:
                        if len(windows) > 0:
                            generated_windows.extend(windows)
                        else:
                            print(f"Generated 0 windows for: {trial_key}")
                    else:
                        print(f"Failed to retrieve windows for: {trial_key}")
                    removed_windows += removed_count
                    
                    if len(message) > 0:
                        err_msg = "\n".join(message)
                        print(f'Errors: {err_msg}')
                    elif trial_key not in trial_cache:
                        if trial is not None and cache_limit != 0:
                            trial_cache[trial_key] = trial
                            if cache_limit > 0 and len(trial_cache) > cache_limit:
                                trial_cache.popitem(False)
                                
                    if progress is not None:
                        progress.update(r_task, advance=1)
        
        total_possible_windows = len(generated_windows) + removed_windows
        if removed_windows > 0:
            print(f"Have dropped {removed_windows} sliding windows from the possible {total_possible_windows} windows")
        return generated_windows

    @staticmethod
    def get_sliding_window_indices(trials, window_size, gap_filling: Callable[[pd.DataFrame, str], pd.DataFrame] | None, feature_extractor: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray, np.ndarray]], predicted_frames = -1, resample = 1, cache = OrderedDict(), cache_limit: int = 0, pointing_only=False, progress=None):
        sliding_windows = []
        removed_windows = 0
        total_possible_windows = 0
        cache_provided = len(cache) > 0
        new_cache = OrderedDict()

        def skip_null_only_windows(window, start=None, end=None):
            # return the full window if no annotations exist for a gesture (e.g. explicit null gesture or non-pointing gesture recorded.)
            if start is None or end is None:
                return True
            
            # if pointing_only:
            #     return (start < window[-1] and start > window[0]) or \
            #         (end < window[-1] and end > window[0]) or \
            #         (start < window[0] and end > window[-1])

            # Keep window if the start or end exist within the window, or they exist either side of the window (e.g. the entire window contains a gesture)
            return (start < window[-1] and start > window[0]) or \
                (end < window[-1] and end > window[0]) or \
                (start < window[0] and end > window[-1])

        r_task = None
        if progress is not None:
            r_task = progress.add_task(f"Creating Sample Windows From Trials", total=len(trials))
        for trial_key, (trial_file, trial_annotations) in trials:
            if trial_key in cache:
                df = cache[trial_key]
            else:
                if cache_provided:
                    print(f"Cache Provided, but unable to locate trial: {trial_key}")
                df = pd.read_csv(trial_file)
                if df is None:
                    print(f"Unable to locate trial: {trial_key}")
                    if progress is not None:
                        progress.advance(r_task)
                    continue
            
                if cache_limit != 0:
                    cache[trial_key] = df
                    if cache_limit > 0 and len(cache) > cache_limit:
                        cache.popitem(False)
            
            if gap_filling is not None:
                df = gap_filling(df, trial_key)
                if df is None:
                    print(f"Failed to gap_fill {trial_key}")
                    if progress is not None:
                        progress.advance(r_task)
                    continue
                new_cache[trial_key] = df
            

            first_pointing_frame = trial_annotations[PointingDatasetBuilder.FIRST_GESTURE_FRAME]
            hold_phase = trial_annotations[PointingDatasetBuilder.HOLD_FRAMES]
            last_gesture_frame = trial_annotations[PointingDatasetBuilder.LAST_HOLD_FRAME]

            if pointing_only:
                length = last_gesture_frame - first_pointing_frame
            else:
                length = trial_annotations[PointingDatasetBuilder.FRAME_COUNT] #if predicted_frames < 0 else trial_annotations[PointingDatasetBuilder.FRAME_COUNT] + window_size - predicted_frames
                # need to check that hold phase is present in resampled windows, so want to adjust based on hold duration and first frame
            
            # make sure that we adjust the start of the sliding windows to ensure that at least one window contains hold_phase frames
            # if hold_phase < resample:
            #     pass
            
            sample_range = np.arange(length)+first_pointing_frame if pointing_only else np.arange(length)

            if window_size == -1 and resample == 1:
                total_possible_windows += 1
                if feature_extractor(df[first_pointing_frame:last_gesture_frame] if pointing_only else df, trial_key)[0] is not None:
                        sliding_windows.extend([(trial_key, trial_file, sample_range, trial_annotations)])
                else:
                    removed_windows += 1
                if progress is not None:
                    progress.advance(r_task)
                continue

            windows = []
            all_possible_sliding_windows = sliding_window_view(sample_range, window_size*resample if window_size > 0 else length)
            for i in range(resample):
                step = 1 if window_size == -1 else (window_size*resample)
                sw = all_possible_sliding_windows[::step, i::resample]
                for j in range(sw.shape[0]):
                    total_possible_windows += 1
                    windows.append(sw[j])
                # print(all_possible_sliding_windows[::(window_size*resample), i::resample])
            # windows = np.concatenate(windows, axis=0)
            
            valid_windows = [(trial_key, trial_file, w, trial_annotations) for w in windows if skip_null_only_windows(w, first_pointing_frame, last_gesture_frame) and feature_extractor(df.loc[w,:], trial_key)[0] is not None]

            removed_windows += len(windows) - len(valid_windows)

            # print(f"Adding {len(valid_windows)} windows for {trial_key}")
            sliding_windows.extend(valid_windows)

            if progress is not None:
                progress.advance(r_task)

        if removed_windows > 0:
            print(f"Have dropped {removed_windows} sliding windows from the possible {total_possible_windows} windows")
        if cache_limit != 0:
            return (sliding_windows, new_cache)
        else:
            return (sliding_windows, None)
    
    def __init__(self, data_directories: list[str], cache: OrderedDict, 
                 gap_filling: Callable[[pd.DataFrame, str], pd.DataFrame|None], 
                 feature_extractor: Callable[[pd.DataFrame, str], tuple[np.ndarray, np.ndarray, np.ndarray]], 
                 predicted_frames: int = -1, window_size = 50, cache_limit = 1024, 
                 frame_restrictions=ANY_PHASE, sample_rate=1, limit=-1, flatten_sequences = False, 
                 exclude: Callable[[str, dict[str, Any]], bool] | None = None, trials = None):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.gap_filling = gap_filling
        self.predicted_frames = predicted_frames if predicted_frames > 0 else -1
        self.sample_rate = sample_rate
        self.windows = []
        self.feature_transformations = []
        self.window_size = window_size
        self.trials = trials if trials is not None else PointingDatasetBuilder.__fetchtrials__(data_directories, limit, exclude)
        self.cache_limit = cache_limit
        self.cache = cache
        self.frame_restrictions = frame_restrictions
        self.flatten_sequences = flatten_sequences
        
    def transform_output_features(self, transformation: Callable[[pd.Series], np.ndarray]):
        self.feature_transformations.append(transformation)
        return self
    
    def build(self, progress_bar=None, workers=8):
        self.windows = PointingDatasetBuilder.parallel_sliding_window_generation(self.trials.items(), self.window_size, self.gap_filling, predicted_frames=self.predicted_frames, resample=self.sample_rate, feature_extractor=self.feature_extractor, trial_cache=self.cache, cache_limit=self.cache_limit, frame_restrictions=self.frame_restrictions, progress=progress_bar, workers=workers)
        
        print(f"cache initialised: {len(self.cache)}")
        print(f"Generated {len(self.windows)} sliding windows for resample of {self.sample_rate}.")
        if len(self.cache) < 1:
            print("Failed to generate windows from trials")
            return None
        print(f"First window frame count: {self.windows[0][2].shape}, step size = {self.windows[0][2][1]-self.windows[0][2][0]}\nFirst Window: {self.windows[0][2]}")
        # print(f"Second window frame count: {self.windows[1][2].shape}, step size = {self.windows[1][2][1]-self.windows[1][2][0]}\nSecond Window: {self.windows[1][2]}")
        print(f"Window {self.sample_rate} frame count: {self.windows[self.sample_rate-1][2].shape}, step size = {self.windows[self.sample_rate-1][2][1]-self.windows[self.sample_rate-1][2][0]}\nWindow {self.sample_rate}: {self.windows[self.sample_rate-1][2]}")
        # print(f"Window {self.sample_rate+1} frame count: {self.windows[self.sample_rate][2].shape}, step size = {self.windows[self.sample_rate][2][1]-self.windows[self.sample_rate][2][0]}\nWindow {self.sample_rate}: {self.windows[self.sample_rate][2]}")

        return PointingDataset(self.windows, self.gap_filling, self.feature_extractor, self.predicted_frames, self.cache_limit, loaded_data_frames=self.cache, flatten_sequences=self.flatten_sequences)
