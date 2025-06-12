## Data
from os import listdir
from os.path import isfile, isdir, join
import json
from typing import Callable
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from collections import OrderedDict

## ML
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, ToTensor
# from torch.utils 
from sklearn.model_selection import StratifiedShuffleSplit

class PointingDataset(Dataset):
    def __init__(self, data: list, feature_extractor: Callable[[pd.DataFrame], np.ndarray], predict_last_frame_only: bool, cache_limit: int = 1024):
        self.data = data
        self.loaded_data_frames = OrderedDict()
        self.feature_extractor = feature_extractor
        self.predict_last_frame_only = predict_last_frame_only
        self.cache_limit = cache_limit

    # want to split data to ensure equal ratio of given class between train and test sets.
    def split_dataset(self, train_ratio, validation_ratio, stratification_field_extractors):
        def get_stratification_fields(sample):
            strat = []
            for sfe in stratification_field_extractors:
                strat.append(sfe(sample))
            return "_".join(strat)
        
        stratified_train_test_split = StratifiedShuffleSplit(1, train_size=train_ratio, random_state=31415926)
        train, test = next(stratified_train_test_split.split(np.zeros(len(self.data)), np.array([get_stratification_fields(sample[-1]) for sample in self.data])))

        stratified_train_validation_split = StratifiedShuffleSplit(1, train_size=validation_ratio, random_state=31415926)
        train, validate = next(stratified_train_validation_split.split(np.zeros(len(train)), np.array([get_stratification_fields(self.data[i][-1]) for i in train])))

        return (train, validate, test)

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
            self.loaded_data_frames[sample_key] = sample_dataframe
            if len(self.loaded_data_frames) > self.cache_limit:
                self.loaded_data_frames.popitem(False)

        features, labels, seq_length = self.feature_extractor(sample_dataframe.loc[window, :])

        if self.predict_last_frame_only:
            labels = labels[-1, :]

        if len(labels.shape) == 1:
            labels = labels[np.newaxis]

        # Some data might be removed once loaded due to NaN values with no padding or imputing, as such we want to not try to extract those frames.
        # print(window.shape[0], window[-1], features.shape, labels.shape)
        # indices_greater_than_frame = np.argwhere(window >= features.shape[0])
        # if indices_greater_than_frame.shape[0] > 0:
        #     window_cap = indices_greater_than_frame[0]
        #     print("Limiting indices used as frames removed during feature extraction", window_cap)
        #     return (features[window[:window_cap], :], labels[window[:window_cap], :], annotations)
        
        return (features, labels, seq_length, annotations)

class PointingDatasetBuilder():
    FRAME_COUNT = "Total Frames"
    TARGET_INFO = "Target"
    BEHAVIOUR_INFO = "Behaviour"
    POINTING_HAND = "Pointing Hand"
    DOMINANT_HAND = "Dominant Hand"
    PONTING_FRAME = "Pointing Frames"
    FIRST_POINTING_FRAME = "First Pointing Frame"

    @staticmethod
    def __fetchtrials__(data_dir: str, annotations_file: str):
        if not isdir(data_dir):
            return None
        if not isfile(annotations_file):
            return None
        data_annotations = None
        with open(annotations_file, 'r') as data_annotations_file:
            data_annotations = json.load(data_annotations_file)
        
        if data_annotations is None:
            return None
        
        trials = {k: (join(data_dir, k), data_annotations[k]) for k in listdir(data_dir)}

        # Fetch annotations for trials, e.g. hold frames, total length, sample rate, behaviour.
        #   Ideally data is in a separate file, or stored in file name.
        # With this data we can then:
        #   - Update structure based on resampling and such, with each element being the 'code' for how to extract the data from the file
        #   - Ensure data is split evenly based on given class (e.g. train, test, and val subsets have same ratio of trials for different behaviours)

        return trials
    
    @staticmethod
    def get_sliding_window_indices(trials, window_size, window_overlap, resample = 1):
        sliding_windows = []
        for trial_key, (trial_file, trial_annotations) in trials:
            length = trial_annotations[PointingDatasetBuilder.FRAME_COUNT]
            # need to check that hold phase is present in resampled windows, so want to adjust based on hold duration and first frame

            first_pointing_frame = trial_annotations[PointingDatasetBuilder.FIRST_POINTING_FRAME]
            hold_phase = trial_annotations[PointingDatasetBuilder.PONTING_FRAME]
            last_pointing_frame = first_pointing_frame+hold_phase
            
            # make sure that we adjust the start of the sliding windows to ensure that at least one window contains hold_phase frames
            if hold_phase < resample:
                pass

            if window_size == -1 and resample == 1:
                sliding_windows.extend([(trial_key, trial_file, np.arange(length), trial_annotations)])
                continue

            windows = []
            all_possible_sliding_windows = sliding_window_view(np.arange(length), window_size*resample if window_size > 0 else length)
            for i in range(resample):
                step = 1 if window_size == -1 else (window_size*resample)-(window_overlap*resample)
                sw = all_possible_sliding_windows[::step, i::resample]
                for j in range(sw.shape[0]):
                    windows.append(sw[j])
                # print(all_possible_sliding_windows[::(window_size*resample)-(window_overlap*resample), i::resample])
            # windows = np.concatenate(windows, axis=0)
            windows = [(trial_key, trial_file, w, trial_annotations) for w in windows if first_pointing_frame < w[-1] and last_pointing_frame > w[0]]
            sliding_windows.extend(windows)
            # break
        # print(sliding_windows[0:4])
        return sliding_windows
    
    # @staticmethod
    # def generate_annotations_file(trials, annotations: Callable[[pd.DataFrame], dict], output_file: str):
    #     if len(trials) < 1:
    #         return False
        
    #     annotation_json = {}
    #     for key, trial_path in trials.items():
    #         if not isfile(trial_path):
    #             annotation_json[key] = { "Error": f"Unable to locate file: {trial_path}" }
    #             continue
            
    #         trial = pd.read_csv(trial_path)
    #         try:
    #             annotation_json[key] = annotations(trial) | {"FILE": trial_path}
    #         except:
    #             print(f"Unable to process trial: {key}")
        
    #     if len(annotation_json) > 0:
    #         with open(output_file, 'w') as annotation_file:
    #             json.dump(annotation_json, annotation_file)

    # ideally want to adjust the window_overlap if not outputting just the final frame
    def __init__(self, dir: str, annotations_file: str, feature_extractor: Callable[[pd.DataFrame], np.ndarray], output_last_frame_only: bool = False, window_size = 50, window_overlap = 1, cache_limit = 1024):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.output_last_frame_only = output_last_frame_only
        self.sample_rates = set()
        self.windows = []
        self.feature_transformations = []
        self.window_size = window_size
        self.window_overlap = window_overlap
        self.trials = PointingDatasetBuilder.__fetchtrials__(dir, annotations_file)
        self.cache_limit = cache_limit
        
    def resample(self, sample_rate):
        if sample_rate in self.sample_rates:
            return self
        self.sample_rates.add(sample_rate)
        new_windows = PointingDatasetBuilder.get_sliding_window_indices(self.trials.items(), self.window_size, self.window_overlap, sample_rate)
        print(f"Generated {len(new_windows)} sliding windows for resample of {sample_rate}. First window frame count: {new_windows[0][2].shape}, step size = {new_windows[0][2][1]-new_windows[0][2][0]}\nFirst Window: {new_windows[0][2]}")
        print(f"Second window frame count: {new_windows[1][2].shape}, step size = {new_windows[1][2][1]-new_windows[1][2][0]}\nSecond Window: {new_windows[1][2]}")
        print(f"Window {sample_rate} frame count: {new_windows[sample_rate-1][2].shape}, step size = {new_windows[sample_rate-1][2][1]-new_windows[sample_rate-1][2][0]}\nWindow {sample_rate}: {new_windows[sample_rate-1][2]}")
        print(f"Window {sample_rate+1} frame count: {new_windows[sample_rate][2].shape}, step size = {new_windows[sample_rate][2][1]-new_windows[sample_rate][2][0]}\nWindow {sample_rate}: {new_windows[sample_rate][2]}")
        self.windows.extend(new_windows)
        
        return self

    def transform_output_features(self, transformation: Callable[[pd.Series], np.ndarray]):
        self.feature_transformations.append(transformation)
        return self
    
    def build(self):
        if len(self.windows) < 1:
            print("No resampling given, manually calling")
            self.windows = PointingDatasetBuilder.get_sliding_window_indices(self.trials.items(), self.window_size, self.window_overlap)
        
        return PointingDataset(self.windows, self.feature_extractor, self.output_last_frame_only, self.cache_limit)


    
