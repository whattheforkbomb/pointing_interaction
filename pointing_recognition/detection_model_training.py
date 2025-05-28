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


class PointingDataset(Dataset):
    def __init__(self, _dir:str, input_features:list, output_features:list, output_last_frame_only:bool=False):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.output_last_frame_only = output_last_frame_only

    def resample(self, sample_rate:list=[None]):
        self.sample_rates = sample_rate
    
    def __len__(self):
        # need to return the length of the dataset
        # This needs to be based on:
        #   Number of trials
        #   Number of windows per trial
        #   Windows can be sliding (e.g. overlap of windows)
        #   Do we want to do resampling as well?
        return 0
    
    def __getitem__(self, idx):
        # Return data (columns containing input) and label/s (for last frame or full batch?)

        return 



def main():

    pass

if __name__ == '__main__':
    main()