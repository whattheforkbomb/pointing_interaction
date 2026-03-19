from pathlib import Path
import sys
from os.path import isfile, join, realpath, dirname, isdir
from os import mkdir
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

from argparse import ArgumentParser
import joblib
from datetime import datetime
import traceback
from collections import OrderedDict
import numpy as np
import pandas as pd
from rich.progress import Progress
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import ConfusionMatrixDisplay

from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import load_input_features, pad_tailing, fill_nan


# Ada - creates models for misclassified data
# Gradient/XGBoost - builds trees to fit residuals, uses regularisation to reduce overfitting
# RandomForrest - Ensemble of of unrelated Decision Trees

# Given a timeseries of multivariate data, output the pointing phase for the last frame.
#   Need to structure data as 1D vector, with features from previous frames 'lagged'
#   Window and sample rate will need to be tuned, e.g. the hold and NA phases may look similar due to lack of movement.
#   Will need to be fast enough to execute with a sliding window over real-time.

def load_output_features(output_feature_list_paths, classification=False):
    output_features = []
    if output_feature_list_paths:
        if isfile(output_feature_list_paths):
            with open(output_feature_list_paths, 'r') as output_features_file:
                for line in output_features_file:
                    output_feature = line.rstrip("\n")
                    if classification:
                        output_feature, class_count = output_feature.split(":")
                        class_count = class_count.split(",")
                        output_feature = (output_feature, int(class_count[0]), [float(x) for x in class_count[1:]])
                    output_features.append(output_feature)
        else:
            print("Unable to locate output features file")
    return output_features

HANDED_NUMERIC_PHASE_LABELS = [
    "NULL",
    "LEFT_START",
    "LEFT_HOLD",
    "RIGHT_START",
    "RIGHT_HOLD"
]

def confusion_matrix(y_true, y_pred, classes):
    confusion_matrices = []
    if len(y.shape) > 1:
        for i in y_true.shape[1]:
            class_count = len(classes)
            # cm = np.zeros((class_count, class_count))
            # for j, k in ((j, k) for j in range(class_count) for k in range(class_count)):
            #     c_true = classes[i][j]
            #     c_pred = classes[i][k]
            #     cm[j,k] = np.sum((y_true[:, i] == c_true) & (y_pred[:, i] == c_pred))

            conf_mat = ConfusionMatrixDisplay.from_predictions(
                y_true[:, i], 
                y_pred[:, i],
                labels=[i for i in range(class_count)],
                display_labels=classes,
                values_format=".2f",
                normalize="pred"
            )
            confusion_matrices.append(conf_mat)
    else:
        class_count = len(classes)
        conf_mat = ConfusionMatrixDisplay.from_predictions(
            y_true, 
            y_pred,
            labels=[i for i in range(class_count)],
            display_labels=classes,
            values_format=".2f",
            normalize="pred"
        )
        confusion_matrices.append(conf_mat)
    return confusion_matrices
    

# def pad_tailing(df, expected_sequence_length, index_cadence=1, dtype=np.float32):
#     missing_rows = expected_sequence_length - df.shape[0]
#     if expected_sequence_length < df.shape[0]:
#         print(f"Somehow ended-up with a dataframe rows ({df.shape[0]}) exceeding the expected length ({expected_sequence_length})")
#     if missing_rows == 0:
#         return df
#     missing_index = np.array([df.index[-1]+((i+1)*index_cadence) for i in range(missing_rows)], dtype=int)
#     missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=dtype)
#     missing_rows = pd.DataFrame(missing_rows, columns=df.columns, index=missing_index)
#     df = pd.concat([df, missing_rows], axis=0)
#     return df

# def fill_nan(df, in_features, out_features, expected_trial_length, log, phase_frame_indices):
#     features_in_dataset = [f for f in in_features if f in df]
#     missing_features = list(set(in_features) - set(features_in_dataset))

#     # Fail if require feature is missing
#     if len(missing_features) > 0:
#         # input_frame = pad(input_frame, 1, missing_features)
#         # print(f"Trial is missing features {log[1]}")
#         # save_logs(log, "ERROR", f"Features are missing: {missing_features}")
#         return None, phase_frame_indices
    
#     # Identify frames containing NaN values and attempt to perform a forward fill
#     nan_index = df[features_in_dataset].isnull()
#     nan_frames = []
#     nan_cols = []
#     if np.any(nan_index):
#         nan_frames = df.index[np.any(nan_index, axis=1)]
#         nan_cols = df[features_in_dataset].columns[nan_index.any()].tolist()
#         df.loc[:, features_in_dataset] = df[features_in_dataset].ffill(axis=0, inplace=False).values
#         # save_logs(log, "WARNING", f"Fill Forward Performed - Filled Frames: {nan_frames}, Filled Columns: {nan_cols}")
    
#     still_nan_index = np.any(df[features_in_dataset].isnull().values, axis=1)
#     if np.any(still_nan_index):
#         # We want to check if forward fill failed (first values were NaN), in which case we want to trim those frames
#         nan_frame_count = np.sum(nan_frames)
#         if nan_frame_count > 0:
#             if nan_frame_count == df.shape[0]:
#                 # save_logs(log, "ERROR", f"Dropped all frames ({nan_frame_count}) from the data frame as at least one feature is NaN: {df[features_in_dataset].columns[np.all(nan_index, axis=0)]}")
#                 return None, phase_frame_indices
        
#         # If the frames within the gesture are not nan, then we can trim the leading NaN frames
#         # if phase_frame_indices is not None:
#         last_nan_frame_before_start = int(df.index[(still_nan_index & df.index[:]<phase_frame_indices[PointingDatasetBuilder.FIRST_GESTURE_FRAME])][-1])
#         # We don't need to check frames after the gesture, as if these are NaN, then frames in the gesture are also NaN
#         # first_nan_frame_after_end = df.index[(still_nan_index & df.index[:]>phase_frame_indices[PointingDatasetBuilder.LAST_GESTURE_FRAME])][-1]

#         # save_logs(log, "WARNING", f"{last_nan_frame_before_start} leading frames were still NaN after forward fill, dropping these.")
#         # else:
#         #     return 
#         df = df.loc[last_nan_frame_before_start+1:, :]
#         # if phase_frame_indices is not None:
#         #     for k in phase_frame_indices.keys():
#         #         phase_frame_indices[k] = phase_frame_indices[k] - last_nan_frame_before_start
    
#     # If we are batching we want data to be padded to the same length, e.g. all sequences in the batch must have the same length
#     # if df.shape[0] < expected_trial_length:
#     #     prepadded_shape = df.shape[0]
#     #     df = pad(df, expected_trial_length)
#     #     save_logs(log, "WARNING", f"Trial data is padded (tail) from {prepadded_shape} to {df.shape}")
    
#     return df, phase_frame_indices

def get_features(dataframe, in_features, out_features, expected_sequence_length, predicted_frames = -1, cadence=1, log=None):
    # shape_logs = []
    # # filtered_dataframe = dataframe
    # shape_logs.append(f"Original dataframe shape {dataframe.shape}")
    # get class indexes from the single pointing phase column. Change to an N x C vector (where C is number of classes) with rows containing class probabilities if trying to predict likely class rather than specific class. Our data doesn't quite suit that, as we don't have fuzzy labels.
    
    sequence_length = dataframe.shape[0]
    # drop nan frames if we're expecting a fixed-length input (LSTM)
    if expected_sequence_length is not None:
        filtered_dataframe = dataframe.loc[~dataframe[in_features].isnull().any(axis=1), :]
        # if filtered_dataframe.shape[0] != dataframe.shape[0]:
        #     save_logs(log, "WARNING", f"Dropped {dataframe.shape[0] - filtered_dataframe.shape[0]} NaN frames.")

        sequence_length = filtered_dataframe.shape[0]
    else:
        filtered_dataframe = dataframe

    output_frame = filtered_dataframe.loc[:, out_features]
    output_frame = output_frame.astype('float32')
    # shape_logs.append(f"output frame shape {output_frame.shape}")

    input_frame = filtered_dataframe.loc[:, in_features].astype('float32')
    
    # We want to pad the leading frames since we want to predict the last n valid frames
    if expected_sequence_length is not None and sequence_length < expected_sequence_length:
        input_frame = pad_tailing(input_frame, expected_sequence_length, index_cadence=cadence)
        output_frame = pad_tailing(output_frame, expected_sequence_length, index_cadence=cadence)
        # save_logs(log, "WARNING", f"Window padded as frame count ({sequence_length}) doesn't match expected sequence length ({expected_sequence_length})")

    # trim output size to predicted frames, if set
    if predicted_frames > 0:
        output_frame = output_frame.iloc[-predicted_frames:, :]

    # float64_cols = list(input_frame.select_dtypes(include='float32'))
    # if len(float64_cols) > 0:
    #     input_frame[float64_cols] = input_frame.loc[:, float64_cols].astype('float32')

    # shape_logs.append(f"input frame shape post float64 => float32 conversion {input_frame.shape}")
    
    # Only want to throw an error if the predicted frames is the window size.
    if input_frame.shape[0] != output_frame.shape[0] and predicted_frames < 0:
        # print(f"Somehow the features ({input_frame.shape[0]}) and labels ({output_frame.shape[0]}) dataframes have different lengths... raw frame: {dataframe.shape}, filtered frame: {filtered_dataframe.shape}", "\n".join(shape_logs))
        # save_logs(log, "ERROR", f"Input Frame ({input_frame.shape[0]}) and Output Frame ({output_frame.shape[0]}) have different lengths...")
        return None, None, None
    
    # print(input_frame.dtypes, output_frame.dtypes)
    nan_input_cols = np.any(np.isnan(input_frame), axis=0)
    nan_output_cols = np.any(np.isnan(output_frame), axis=0)
    if np.any(nan_input_cols) or np.any(nan_output_cols):
        # print(input_frame, output_frame)
        # print(f"Either the input or output contains fields with missing values. Input - {np.sum(nan_input_cols)} cols, Output - {np.sum(nan_output_cols)} cols")
        # save_logs(log, "ERROR", f"Either the input or output contains fields with missing values. Input - {np.sum(nan_input_cols)} cols, Output - {np.sum(nan_output_cols)} cols")
        return None, None, None
    
    invalid_frame_for_batch = False
    if expected_sequence_length is not None and input_frame.shape[0] > expected_sequence_length:
        # save_logs(log, "ERROR", f"Somehow ended-up with an input frame with more rows ({input_frame.shape}) than expected input window frame count ({expected_sequence_length}))")
        invalid_frame_for_batch = True
    if (predicted_frames > 0 and output_frame.shape[0] > predicted_frames) or (expected_sequence_length is not None and output_frame.shape[0] > expected_sequence_length):
        # save_logs(log, "ERROR", f"Somehow ended-up with an output frame with more rows ({output_frame.shape}) than expected predicted frame count ({predicted_frames if predicted_frames > 0 else expected_sequence_length}))")
        invalid_frame_for_batch = True
    
    if invalid_frame_for_batch:
        return None, None, None

    # float64_cols = list(input_frame.select_dtypes(include='float64'))
    # if len(float64_cols) > 0:
    #     save_logs(log, "WARNING", f"Features with `Double' dtype are present even after converting to `Float'... {float64_cols}")

    return (input_frame.loc[:, in_features].values, output_frame.values, sequence_length)


# Program Start
data_cache = OrderedDict()
parser = ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",   help="Path to directory containing training data.")
parser.add_argument("-i", "--input_features",           type=Path, nargs="?",   help="Paths to files containing input features",        default=None)
parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing output features",         default=None)
parser.add_argument("-e", "--export_dir",               type=Path, nargs="?",   help="Path to directory to save checkpoints",           default=None)
parser.add_argument("-c", "--cache_limit",              type=int,               help="Size of cache for trial data.",                   default=6000)
# parser.add_argument("-r", "--resample",                 type=int,  nargs="?",   help="Factor with which to downsample data.",           default=None)
args = parser.parse_args()

input_feature_path = args.input_features
input_features = load_input_features(input_feature_path, False)
if len(input_features) < 1:
    print(f"Not input features found at: {input_feature_path}")
    exit(2)

output_features = load_output_features(args.output_features, classification=True)
if len(output_features) < 1:
    parser.exit(1, f"Unable to locate output features at given path: {args.output_features}")

if args.export_dir is None or not isdir(args.export_dir):
    print("Export dir not given.")
    parser.print_help()
    exit(1)

output_features = [x[0] for x in output_features]

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

output_path = join(args.export_dir, f"AdaBoost_{timestamp}")
if not isdir(output_path):
    mkdir(output_path)
model_output_path = join(output_path, "model.pkl")
metrics_output_path = join(output_path, "metrics")
if not isdir(metrics_output_path):
    mkdir(metrics_output_path)

training_data_dir = args.training_data_dir
cache_limit = args.cache_limit
resample = 5 # 20Hz
window_size = 5
predicted_frames = 1 # only want to label the last frame
expected_sequence_length = 350

trials = PointingDatasetBuilder.__fetchtrials__(args.training_data_dir, restrictions = None)
dataset_builder = PointingDatasetBuilder(
    training_data_dir, 
    data_cache,
    lambda df, trial_key, pfi: fill_nan(df, input_features, output_features, expected_sequence_length, None, phase_frame_indices=pfi),
    lambda df, trial_key: get_features(df, input_features, output_features, None, predicted_frames, resample), 
    predicted_frames=predicted_frames,
    window_size=window_size, 
    cache_limit=cache_limit,
    frame_restrictions=PointingDatasetBuilder.CONTAINS_GESTURE,
    sample_rate=resample,
    flatten_sequences=True,
    trials=trials
)
collate_func = lambda data_tuple: PointingDataset.collate(data_tuple, expected_sequence_length//resample, window_size, predicted_frames, flattened=True)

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

# Unable to pass generator, or partially train, must provide the full set of data...
print("Fetching subsets")
batch_size = 128
train_dataloader = DataLoader(dataset, batch_size, sampler=SubsetRandomSampler(train_indices), collate_fn=collate_func)
train_subset_x = np.zeros((train_indices.shape[0], len(input_features) * window_size))
train_subset_y = np.zeros(train_indices.shape[0])

with Progress() as p_bar:
    c_task = p_bar.add_task(f"Building training input and output matrices: ", total=len(train_dataloader))
    for i, (x, y, size, meta, dropped) in enumerate(train_dataloader):
        print(f"processing {i}, {x.shape}, {y.shape}")
        start = batch_size*i
        end = start+batch_size
        if end > train_subset_y.shape[0]:
            end = train_subset_y.shape[0]
        train_subset_x[start:end, :] = x.numpy()[:,...]
        train_subset_y[start:end] = y.numpy().ravel()
        p_bar.advance(c_task, 1)
print(train_subset_x.shape, train_subset_y.shape)
    
# We also want to do 'bag-of-features', generating the mean, stddev, variance, etc, on the window to get more features.
ab_classifier_model = AdaBoostClassifier()
print("Training AdaBoost Classifier")
ab_classifier_model = ab_classifier_model.fit(train_subset_x, train_subset_y)
del train_subset_x
del train_subset_y

test_dataloader = DataLoader(dataset, batch_size, sampler=SubsetRandomSampler(test_indices), collate_fn=collate_func)
test_subset_x = np.zeros((test_indices.shape[0], len(input_features) * window_size))
test_subset_y = np.zeros(test_indices.shape[0])

with Progress() as p_bar:
    c_task = p_bar.add_task(f"Building testing input and output matrices: ", total=len(train_dataloader))
    for i, (x, y, size, meta, dropped) in enumerate(test_dataloader):
        # print(f"processing {i}, {x.shape}, {y.shape}")
        start = batch_size*i
        end = start+batch_size
        if end > test_subset_y.shape[0]:
            end = test_subset_y.shape[0]
        test_subset_x[start:end, :] = x.numpy()[:,...]
        test_subset_y[start:end] = y.numpy().ravel()
        p_bar.advance(c_task, 1)

print(test_subset_x.shape, test_subset_y.shape)
score = ab_classifier_model.score(test_subset_x, test_subset_y)
print(f"Model Accuracy = {score}")


# y_true = np.zeroslike(test_subset_y)
y_pred = ab_classifier_model.predict(test_subset_x)
confusions = confusion_matrix(test_subset_y, y_pred, HANDED_NUMERIC_PHASE_LABELS)
fig, axes = plt.subplots(ncols=1, nrows=1, figsize=(16,9))
# axis_labels = ["Left Hand", "Right Hand"]
for i, cm in enumerate(confusions):
    cm.plot(ax = axes[0, i])
    # axes[0, i].set_title(axis_labels[i])

fig.savefig(join(metrics_output_path, "ConfusionMatrix.png"))

with open(f'{metrics_output_path}_Metrics.txt', 'w') as metrics_file:
    metrics_file.write(f"Model Accuracy = {score}\n")

# save
joblib.dump(ab_classifier_model, model_output_path) 

# load
# clf2 = joblib.load(model_output_path)
