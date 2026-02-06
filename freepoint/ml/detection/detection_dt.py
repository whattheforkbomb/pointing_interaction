import sys
from os.path import isfile, realpath, dirname
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

import joblib
from datetime import datetime
import traceback
from collections import OrderedDict
import numpy as np
import pandas as pd
from rich.progress import Progress

from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score

from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder

# Ada - creates models for misclassified data
# Gradient/XGBoost - builds trees to fit residuals, uses regularisation to reduce overfitting
# RandomForrest - Ensemble of of unrelated Decision Trees

# Given a timeseries of multivariate data, output the pointing phase for the last frame.
#   Need to structure data as 1D vector, with features from previous frames 'lagged'
#   Window and sample rate will need to be tuned, e.g. the hold and NA phases may look similar due to lack of movement.
#   Will need to be fast enough to execute with a sliding window over real-time.



## Dataset building/setup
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

    if "POINTING_PHASE" in out_features:
        phase = filtered_dataframe.loc[:, "POINTING_PHASE"].values #.astype('int16').values
        shape_logs.append(f"output length prior to dataframe {phase.shape}")
        encoded_phase = np.zeros((filtered_dataframe.shape[0]), dtype=np.int64)
        encoded_phase[(phase[:] != "HOLD_PHASE") & (phase[:] != "START_PHASE")] = 0
        encoded_phase[(phase[:] == "START_PHASE")] = 1
        encoded_phase[(phase[:] == "HOLD_PHASE")] = 2
        output_frame = pd.DataFrame(encoded_phase, columns=["POINTING_PHASE"], index=filtered_dataframe.index.copy())
        # print(f"window_size = {phase.shape}, output size={encoded_phase.shape}, output_frame={output_frame}")
    else:
        output_frame = filtered_dataframe.loc[:, out_features]
    output_frame = output_frame.astype('int64')
    shape_logs.append(f"output frame shape {phase.shape}")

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

# Classifier Training


# Program Start
data_cache = OrderedDict()
input_feature_path = "C:/Users/james/OneDrive - University of Bath/casual_pointing/interaction_study/training/pointing_dataset/TRAD_ML_FEATURES/positional.txt"
input_features = []
if isfile(input_feature_path):
    with open(input_feature_path, 'r') as input_features_file:
        for line in input_features_file:
            input_features.append(line.rstrip("\n"))
if len(input_features) < 1:
    print(f"Not input features found at: {input_feature_path}")
    exit(2)
output_features = ["POINTING_PHASE"]
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = f"C:/Users/james/OneDrive - University of Bath/casual_pointing/interaction_study/training/ensemble_models/AdaBoost_{timestamp}.pkl"
training_data_dir = "C:/Users/james/OneDrive - University of Bath/casual_pointing/interaction_study/training/pointing_dataset/AUGMENTED"
annotations_file = "C:/Users/james/OneDrive - University of Bath/casual_pointing/interaction_study/training/pointing_dataset/Annotations.json"
cache_limit = 12000
resample = 5 # 20Hz
window_size = 5
expected_sequence_length = 350
dataset_builder = PointingDatasetBuilder(
    training_data_dir, 
    annotations_file, 
    data_cache,
    lambda df, trial_key: fill_nan(df, input_features, output_features, expected_sequence_length),
    lambda df, trial_key: get_features(df, input_features, output_features, None), 
    predicted_frames=1,
    window_size=window_size, 
    cache_limit=cache_limit,
    sample_rate=resample,
    flatten_sequences=True,
    limit=1000
)

dataset = None
print("Preparing Dataset")
with Progress() as p_bar: 
    dataset = dataset_builder.build(progress_bar=p_bar)

if dataset is None:
    print("Unable to successfully load the dataset")
    exit(1)

# split dataset 80:20, to get train - test subsets
# Additionally, stratify the data so that the same ratio of hand pointing behaviours are seen
print("Splitting into subsets")
print(f"dataset found {len(dataset)} windows")
train_indices, test_indices = next(dataset.train_test_split(0.8, [
    lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1]
    # lambda a: "TRUE" if a[PointingDatasetBuilder.DOMINANT_HAND] == a[PointingDatasetBuilder.POINTING_HAND] else "FALSE"
]))
print(f"dataset found {len(dataset)} windows")

# Unable to pass generator, or partially train, must provide the full set of data...
print("Fetching subsets")
train_dataloader = DataLoader(dataset, 1, sampler=SubsetRandomSampler(train_indices))
train_subset_x = np.zeros((train_indices.shape[0], len(input_features) * window_size))
train_subset_y = np.zeros((train_indices.shape[0], 1))

print(train_subset_x.shape, train_subset_y.shape)
for i, (x, y, size, meta) in enumerate(train_dataloader):
    # print(f"processing {i}, {x.shape}, {y.shape}")
    train_subset_x[i, :] = x.numpy()[0,...]
    train_subset_y[i, :] = y.numpy()[0,...]
print(train_subset_x.shape, train_subset_y.shape)
    
# We also want to do 'bag-of-features', generating the mean, stddev, variance, etc, on the window to get more features.
ab_classifier_model = AdaBoostClassifier()
print("Training AdaBoost Classifier")
ab_classifier_model = ab_classifier_model.fit(train_subset_x, train_subset_y.ravel())
del train_subset_x
del train_subset_y

test_dataloader = DataLoader(dataset, 1, sampler=SubsetRandomSampler(test_indices))
test_subset_x = np.zeros((test_indices.shape[0], len(input_features) * window_size))
test_subset_y = np.zeros((test_indices.shape[0], 1))
for i, (x, y, size, meta) in enumerate(test_dataloader):
    # print(f"processing {i}, {x.shape}, {y.shape}")
    test_subset_x[i, :] = x.numpy()[0,...]
    test_subset_y[i, :] = y.numpy()[0,...]
print(test_subset_x.shape, test_subset_y.shape)
score = ab_classifier_model.score(test_subset_x, test_subset_y.ravel())
print(f"Model Accuracy = {score}")

# save
joblib.dump(ab_classifier_model, "model.pkl") 

# load
# clf2 = joblib.load("model.pkl")
