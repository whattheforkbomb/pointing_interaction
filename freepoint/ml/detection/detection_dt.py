from pathlib import Path
import sys
from os.path import isfile, join, realpath, dirname, isdir
from os import mkdir, listdir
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
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_fscore_support, balanced_accuracy_score
import matplotlib.pyplot as plt
import matplotlib as mpl
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import load_input_features, load_output_features, pad_tailing, fill_nan


# Ada - creates models for misclassified data
# Gradient/XGBoost - builds trees to fit residuals, uses regularisation to reduce overfitting
# RandomForrest - Ensemble of of unrelated Decision Trees

# Given a timeseries of multivariate data, output the pointing phase for the last frame.
#   Need to structure data as 1D vector, with features from previous frames 'lagged'
#   Window and sample rate will need to be tuned, e.g. the hold and NA phases may look similar due to lack of movement.
#   Will need to be fast enough to execute with a sliding window over real-time.

HANDED_NUMERIC_PHASE_LABELS = [
    "NULL",
    "LEFT_START",
    "LEFT_HOLD",
    "RIGHT_START",
    "RIGHT_HOLD"
] 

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

# How to extract features and labels from the data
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
        if output_frame.ndim > 1:
            output_frame = output_frame.iloc[-predicted_frames:, :]
        else:
            output_frame = output_frame.iloc[-predicted_frames:]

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

def build_phase_confusion_matrix(labels, predictions, sequence_lengths, annotations, confusion_matrix):
    (_, _, output_matrix, get_groups) = confusion_matrix
    sequence_start = 0
    for j, annotation in enumerate(annotations):
        groups = get_groups(annotation)
        sequence_end = int(sequence_lengths[j])
        sequence_labels = labels[sequence_start:sequence_end]
        sequence_output = predictions[sequence_start:sequence_end]
        if len(sequence_output) != len(sequence_labels):
            print(sequence_lengths, sequence_start, sequence_end)
            print(sequence_output, predictions)
            print(sequence_labels, labels)
            assert len(sequence_output) == len(sequence_labels)
        sequence_start = sequence_start + sequence_end
        for g in groups:
            output_matrix[g]["ACTUAL"].extend(sequence_labels)
            output_matrix[g]["PREDICTION"].extend(sequence_output)

def plot_phase_confusion_matrix(plot_dir, idx, plots, lpocv_average=False):
    # reset
    if plot_dir is None:
        name, class_size, output_matrix, _ = plots
        for k in output_matrix.keys():
            output_matrix[k]["ACTUAL"] = []
            output_matrix[k]["PREDICTION"] = []
        return
    
    if not isdir(plot_dir):
        mkdir(plot_dir)

    cmap = 'bone'
    norm = mpl.colors.Normalize(vmin=0., vmax=1.)
    overall_stats_labels = ["Class","Behaviour","Accuracy","Precision","Recall","MacroF1-Score"]
    overall_stats = []
    (name, class_size, output_matrix, _) = plots
    fig, axes = plt.subplots(ncols=len(output_matrix), nrows=1, figsize=(16,9), sharex=True, sharey=True)
    fig.suptitle("Phase Confusion Matrices")
    class_labels = ["NULL", "LEFT_START", "LEFT_HOLD", "RIGHT_START", "RIGHT_HOLD"]
    for i, (name, class_size, output_matrix, trial_level_metrics, _) in enumerate(plots):
        match class_size:
            case 1:
                class_labels = ["NULL", "POINTING"]
            case 3 if "POINTING_PHASE_NUMERIC" in name:
                class_labels = ["NULL", "START", "HOLD"]
            case 3 if not "POINTING_PHASE_NUMERIC" in name:
                class_labels = ["NULL", "LEFT_POINTING", "RIGHT_POINTING"]
            case 5:
                class_labels = ["NULL", "LEFT_START", "LEFT_HOLD", "RIGHT_START", "RIGHT_HOLD"]
        output_stats = []
        for j, k in enumerate(output_matrix.keys()):
            if type(axes) is np.ndarray:
                if len(axes.shape) == 1:
                    ax = axes[j]
                else:
                    ax = axes[0, j]
                ax.set_title(k)
            else: 
                ax = axes
                ax.set_title("Overall")

            predictions_present = len(output_matrix[k]["ACTUAL"]) > 0 and len(output_matrix[k]["PREDICTION"]) > 0
            if predictions_present:
                print(class_labels, [i for i in range(len(class_labels))])
                conf_mat = ConfusionMatrixDisplay.from_predictions(
                    output_matrix[k]["ACTUAL"], 
                    output_matrix[k]["PREDICTION"],
                    labels=[i for i in range(len(class_labels))],
                    display_labels=class_labels,
                    values_format=".2f",
                    normalize="true",
                    colorbar=False,
                    cmap=cmap,
                    xticks_rotation="vertical",
                    im_kw={'cmap': cmap, 'norm': norm}
                )
                accuracy = balanced_accuracy_score(output_matrix[k]["ACTUAL"], output_matrix[k]["PREDICTION"])
                conf_mat.plot(ax=ax, colorbar=False, cmap=cmap, im_kw={'cmap': cmap, 'norm': norm}, xticks_rotation='vertical')
                prec, recall, fscore, _ = precision_recall_fscore_support(
                    output_matrix[k]["ACTUAL"], 
                    output_matrix[k]["PREDICTION"], 
                    labels=[i for i in range(len(class_labels))], 
                    average='macro'
                )
                output_stats.append({
                    overall_stats_labels[0]: name,
                    overall_stats_labels[1]: k,
                    overall_stats_labels[2]: accuracy,
                    overall_stats_labels[3]: prec,
                    overall_stats_labels[4]: recall,
                    overall_stats_labels[5]: fscore
                })
            else:
                # plt.setp(ax, xlim=(0,1.), ylim=(0,1.))
                # ax.set_aspect(aspect='equal', anchor='C', adjustable='box')
                ax.text(0.5, 0.5, "N/A")

                ax.set_xlabel("Predicted Label")
                # ax.set_ylabel("True Label")

                ax.get_xaxis().set_ticks([])
                ax.get_yaxis().set_ticks([])

            if j == 0:
                ax.set_ylabel(f"{name} - {ax.get_ylabel()}")
            # ax.get_images()[0].set_clim(0, 1)
        output_stats = pd.DataFrame(output_stats, columns=overall_stats_labels)
        if lpocv_average:
            output_stats_values = output_stats.loc[:, overall_stats_labels[2:]].mean(axis=0, numeric_only=True).values
            output_stats = pd.DataFrame({
                overall_stats_labels[0]: name,
                overall_stats_labels[1]: "LPOCV_MEAN",
                overall_stats_labels[2]: output_stats_values[0],
                overall_stats_labels[3]: output_stats_values[1],
                overall_stats_labels[4]: output_stats_values[2],
                overall_stats_labels[5]: output_stats_values[3]
            }[[name, "LPOCV_MEAN", *output_stats]], columns=overall_stats_labels)
        overall_stats.append(output_stats)

    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, cax=None, orientation='vertical', location='right', fraction=.1)

    # Log Stats
    overall_stats = overall_stats[0] if len(overall_stats) < 2 else pd.concat(overall_stats, axis=0, ignore_index=True)
    overall_stats.to_csv(join(plot_dir, f"{idx}-OverallClassificationStats.csv"), index=False)
    with open(join(plot_dir, f"{idx}-OverallClassificationStats.csv"), 'w') as overall_err_stats_file:
        overall_err_stats_file.write("\n".join(overall_stats))

    fig.savefig(join(plot_dir, f"{idx}-ConfusionMatrix.png"))
    plt.close(fig)

def get_groups(a):
    groups = ["OVERALL"]
    match a.get(PointingDatasetBuilder.BEHAVIOUR_INFO, [None, "NOT POINTING"])[1]:
        case "HIPFIRE" | "HIP-FIRE":
            groups.append("HIPFIRE")
        case "PROXIMAL":
            groups.append("PROXIMAL")
        case "OUTSTRETCHED":
            groups.append("OUTSTRETCHED")
        case _:
            groups.append("NOT POINTING")
    return groups
    
## Program Start
data_cache = OrderedDict()
parser = ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",   help="Path to directory containing training data.")
parser.add_argument("-i", "--input_features",           type=Path, nargs="?",   help="Paths to files containing input features",        default=None)
parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing output features",         default=None)
parser.add_argument("-e", "--export_dir",               type=Path, nargs="?",   help="Path to directory to save checkpoints",           default=None)
parser.add_argument("-1", "--one_handed",               default=False, action='store_const', const=True, help="Restrict data to just one handed")
parser.add_argument("-c", "--cache_limit",              type=int,               help="Size of cache for trial data.",                   default=6000)
# parser.add_argument("-r", "--resample",                 type=int,  nargs="?",   help="Factor with which to downsample data.",           default=None)
args = parser.parse_args()

input_feature_path = args.input_features
input_features = load_input_features(input_feature_path, False)
if len(input_features) < 1:
    print(f"No input features found at: {input_feature_path}")
    exit(2)

output_feature_list = load_output_features(args.output_features, classification=True)
if len(output_feature_list) < 1:
    parser.exit(1, f"Unable to locate output features at given path: {args.output_features}")

if args.export_dir is None or not isdir(args.export_dir):
    print("Export dir not given.")
    parser.print_help()
    exit(1)

output_features = [x[0] for x in output_feature_list][0]
output_weights = np.array([x[-1] for x in output_feature_list][0])
# output_weights = output_weights - np.min(output_weights)
# output_weights = output_weights + 1
# max_weight = np.max(output_weights)
# output_weights = output_weights / max_weight
print(f"Loaded scaled output weights: {output_weights}")

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

output_path = join(args.export_dir, f"AdaBoost_{timestamp}")
if not isdir(output_path):
    mkdir(output_path)
model_output_path = join(output_path, "model.pkl")
metrics_output_path = join(output_path, "metrics")
if not isdir(metrics_output_path):
    mkdir(metrics_output_path)
dataset_builder_logfile = join(output_path, "dataset_builder_logs.tsv")

training_data_dirs = args.training_data_dir
cache_limit = args.cache_limit

trials = PointingDatasetBuilder.__fetchtrials__(
    training_data_dirs,
    restrictions=None if not args.one_handed else lambda _, trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT"#, 
    # limit=1000
)
train_trials, validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
    trials, 0.2, 
    lambda a: a[PointingDatasetBuilder.DATASET_ID],
    lambda a: a[PointingDatasetBuilder.PARTICIPANT]
)

sample_rate = 5
window_size = 100 // sample_rate
predicted_frames = 1
expected_trial_length = 450
trials = train_trials | validate_trials
lpocv_fold_count = 3

lpocv_metrics = [f for f in listdir(metrics_output_path) if isfile(f) and "LPOCV" in f]
if len(lpocv_metrics) < 1:
    def process_lpocv(fold_idx, dataset, train_indices, validate_indices, input_features, window_size, lpocv_queue, p_bar):
        try:
            # split dataset 80:20, to get train - test subsets
            # Additionally, stratify the data so that the same ratio of hand pointing behaviours are seen
            print(f"{fold_idx} - Splitting into subsets")
            train_sample_count = train_indices.shape[0]
            print(f"{fold_idx} - dataset found {train_sample_count} windows")

            # Unable to pass generator, or partially train, must provide the full set of data...
            print(f"{fold_idx} - Fetching subsets")
            train_subset_x = np.zeros((train_sample_count, len(input_features) * window_size))
            train_subset_y = np.zeros(train_sample_count)

            c_task = p_bar.add_task(f"{fold_idx} - Building training input and output matrices: ", total=train_sample_count)
            for i in train_indices:
                x, y, size, meta = dataset[i]
                print(f"{fold_idx} - processing {i}, {x.shape}, {y.shape}")
                train_subset_x[i, :] = x[:,...]
                train_subset_y[i] = y[0]
                p_bar.advance(c_task, 1)
            p_bar.remove(c_task)
            
            ab_classifier_model = AdaBoostClassifier()
            print(f"{fold_idx} - Training AdaBoost Classifier")
            ab_classifier_model = ab_classifier_model.fit(train_subset_x, train_subset_y)
            
            del train_subset_x
            del train_subset_y
            lpocv_queue.put((fold_idx, validate_indices, ab_classifier_model))
        except Exception as ex:
            lpocv_queue.put((fold_idx, None, ex))
        
    lpocv_dataset_builder = PointingDatasetBuilder(
        training_data_dirs, 
        data_cache,
        lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=None, phase_frame_indices=phase_frame_indices),
        lambda df, trial_key: get_features(df, input_features, output_features, None, predicted_frames, sample_rate), 
        predicted_frames, 
        window_size,
        cache_limit,
        overlapping=True,
        omit_nearby_windows=True,
        flatten_sequences=True,
        frame_restrictions=PointingDatasetBuilder.ANY_PHASE,
        sample_rate=sample_rate,
        trials=trials
    )

    lpocv_dataset = None
    with Progress() as p_bar: 
        lpocv_dataset, lpocv_dataset_breakdown, __ignore = lpocv_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
        # dataset_breakdown_ppstr = json.dumps(lpocv_dataset_breakdown, indent=1)
        print(f"LPOCV Dataset breakdown:\n{lpocv_dataset_breakdown}")
    lpocv_queue = Queue()
    with Progress(transient=True) as p_bar:
        cv_folds = lpocv_dataset.nested_leavepout_split(
            lpocv_fold_count, 
            lambda a: a[PointingDatasetBuilder.DATASET_ID],
            lambda a: a[PointingDatasetBuilder.PARTICIPANT],
            p_bar=p_bar
        )
        confusion_matrix = []
        for of, of_size, _ in output_feature_list:
            cm = {
                f"{i}": {
                    "ACTUAL": [],
                    "PREDICTION": []
                } for i in range(len(cv_folds))
            }
            confusion_matrix.append((of, of_size, cm, lambda i: [f"{i}"]))
        lpocv_plot_func = lambda plot_dir, idx, cm=confusion_matrix: plot_phase_confusion_matrix(plot_dir, idx, cm, lpocv_average=True)
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = [
                executor.submit(process_lpocv, fold_idx, lpocv_dataset, train_indices, validate_indices, fields, input_features, window_size, lpocv_queue, p_bar)
                for fold_idx, (train_indices, validate_indices, fields) in enumerate(cv_folds)
            ]
            for future in as_completed(futures):
                while not lpocv_queue.empty():
                    fold_idx, validate_indices, adt = lpocv_queue.get()
                    if validate_indices is None:
                        print(f"LPOCV Fold {fold_idx} could not be performed:\n{''.join(traceback.format_exception(adt))}")
                    else:
                        print(f"{fold_idx} - Testing model")
                        test_sample_count = validate_indices.shape[0]
                        test_subset_x = np.zeros((test_sample_count, len(input_features) * window_size))
                        test_subset_y = np.zeros(test_sample_count)

                        c_task = p_bar.add_task(f"{fold_idx} - Building testing input and output matrices: ", total=test_sample_count)
                        for i in validate_indices:
                            x, y, size, meta = lpocv_dataset[i]
                            # print(f"processing {i}, {x.shape}, {y.shape}")
                            test_subset_x[i, :] = x[:,...]
                            test_subset_y[i] = y[0]
                            p_bar.advance(c_task, 1)
                        p_bar.remove(c_task)

                        lpocv_build_func = lambda labels, predictions, sequence_lengths, annotations, cm=confusion_matrix: build_phase_confusion_matrix(labels, predictions, sequence_lengths, fold_idx, cm)
                        c_task = p_bar.add_task(f"{fold_idx} - Getting adt predictions against Validation", total=None)
                        y_pred = adt.predict(test_subset_x)
                        p_bar.reset(c_task, description=f"{fold_idx} - Evaluating predictions", total=validate_indices.shape[0])
                        for i in validate_indices:
                            tinputs, tlabels, tseq_lengths, tannotations = lpocv_dataset[i]
                            lpocv_build_func(tlabels, y_pred[i], tseq_lengths, tannotations)
                            p_bar.advance(c_task, 1)
                        p_bar.remove(c_task)
                        
                        score = adt.score(test_subset_x, test_subset_y)
                        print(f"{fold_idx} - Model Accuracy = {score}")
                        with open(join(metrics_output_path, f"LPOCV_{fold_idx}-Metrics.txt"), 'w') as metrics_file:
                            metrics_file.write(f"Model Accuracy = {score}\n")

                        del test_subset_x
                        del test_subset_y
        del lpocv_dataset
else:
    print(f"Previously performed LPOCV: {lpocv_metrics}")

if not isfile(join(metrics_output_path, "Test-OverallClassificationStats.csv")):
    train_dataset_builder = PointingDatasetBuilder(
        training_data_dirs, 
        data_cache,
        lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=None, phase_frame_indices=phase_frame_indices),
        lambda df, trial_key: get_features(df, input_features, output_features, None, predicted_frames, sample_rate), 
        predicted_frames, 
        window_size,
        cache_limit,
        overlapping=True,
        omit_nearby_windows=True,
        flatten_sequences=True,
        frame_restrictions=PointingDatasetBuilder.ANY_PHASE,
        sample_rate=sample_rate,
        trials=train_trials
    )
    # collate_func = lambda data_tuple: PointingDataset.collate(data_tuple, expected_trial_length//sample_rate, window_size, predicted_frames, True)

    print("Preparing Dataset")
    train_dataset = None
    with Progress() as p_bar: 
        train_dataset, train_dataset_breakdown, __ignore = train_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
        # dataset_breakdown_ppstr = json.dumps(train_dataset_breakdown, indent=1)
        print(f"Training Dataset breakdown:\n{train_dataset_breakdown}")

    if train_dataset is None:
        print("Unable to successfully load the dataset")
        exit(1)

    # split dataset 80:20, to get train - test subsets
    # Additionally, stratify the data so that the same ratio of hand pointing behaviours are seen
    print("Splitting into subsets")
    train_sample_count = len(train_dataset)
    print(f"dataset found {train_sample_count} windows")

    # Unable to pass generator, or partially train, must provide the full set of data...
    print("Fetching subsets")
    train_subset_x = np.zeros((train_sample_count, len(input_features) * window_size))
    train_subset_y = np.zeros(train_sample_count)

    with Progress() as p_bar:
        c_task = p_bar.add_task(f"Building training input and output matrices: ", total=train_sample_count)
        for i in range(train_sample_count):
            x, y, size, meta = train_dataset[i]
            print(f"processing {i}, {x.shape}, {y.shape}")
            train_subset_x[i, :] = x[:,...]
            train_subset_y[i] = y[0]
            p_bar.advance(c_task, 1)
    print(train_subset_x.shape, train_subset_y.shape)
        
    # We also want to do 'bag-of-features', generating the mean, stddev, variance, etc, on the window to get more features.
    ab_classifier_model = AdaBoostClassifier()
    print("Training AdaBoost Classifier")
    ab_classifier_model = ab_classifier_model.fit(train_subset_x, train_subset_y)
    data_cache.clear()
    del train_dataset
    del train_subset_x
    del train_subset_y

    test_dataset_builder = PointingDatasetBuilder(
        training_data_dirs, 
        data_cache,
        lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=None, phase_frame_indices=phase_frame_indices),
        lambda df, trial_key: get_features(df, input_features, output_features, None, predicted_frames, sample_rate), 
        predicted_frames,
        window_size,
        cache_limit,
        overlapping=True,
        omit_nearby_windows=False,
        flatten_sequences=True,
        frame_restrictions=PointingDatasetBuilder.ANY_PHASE,
        sample_rate=sample_rate,
        trials=test_trials
    )
    # collate_func = lambda data_tuple: PointingDataset.collate(data_tuple, expected_trial_length//sample_rate, window_size, predicted_frames, True)

    print("Preparing Dataset")
    test_dataset = None
    with Progress() as p_bar: 
        test_dataset, test_dataset_breakdown, __ignore = test_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
        # dataset_breakdown_ppstr = json.dumps(test_dataset_breakdown, indent=1)
        print(f"Testing Dataset breakdown:\n{test_dataset_breakdown}")

    if test_dataset is None:
        print("Unable to successfully load the test dataset")
        exit(1)
    test_sample_count = len(test_dataset)
    print(f"dataset found {test_sample_count} windows")
    test_subset_x = np.zeros((test_sample_count, len(input_features) * window_size))
    test_subset_y = np.zeros(test_sample_count)

    with Progress() as p_bar:
        c_task = p_bar.add_task(f"Building testing input and output matrices: ", total=test_sample_count)
        for i in range(test_sample_count):
            x, y, size, meta = test_dataset[i]
            print(f"processing {i}, {x.shape}, {y.shape}")
            test_subset_x[i, :] = x[:,...]
            test_subset_y[i] = y[0]
            p_bar.advance(c_task, 1)

    print(test_subset_x.shape, test_subset_y.shape)
    score = ab_classifier_model.score(test_subset_x, test_subset_y)
    print(f"Model Accuracy = {score}")

    confusion_matrix_list = []
    for of, of_size, _ in output_feature_list:
        cm = {
            "OVERALL": {
                "ACTUAL": [],
                "PREDICTION": []
            },
            "HIPFIRE": {
                "ACTUAL": [],
                "PREDICTION": []
            },
            "PROXIMAL": {
                "ACTUAL": [],
                "PREDICTION": []
            },
            "OUTSTRETCHED": {
                "ACTUAL": [],
                "PREDICTION": []
            },
            "NOT POINTING": {
                "ACTUAL": [],
                "PREDICTION": []
            }
        }
        confusion_matrix_list.append((of, of_size, cm, get_groups))
    confusion_matrix_list = confusion_matrix_list[0]
    report_func = (
        lambda plot_dir, idx, cm=confusion_matrix_list: plot_phase_confusion_matrix(plot_dir, idx, cm),
        lambda labels, predictions, sequence_lengths, annotations, cm=confusion_matrix_list: build_phase_confusion_matrix(labels, predictions, sequence_lengths, annotations, cm),
    )

    # y_true = np.zeroslike(test_subset_y)
    y_pred = ab_classifier_model.predict(test_subset_x)
    for i in range(y_pred.shape[0]):
        tinputs, tlabels, tseq_lengths, tannotations = test_dataset[i]
        report_func[1](tlabels, y_pred[i], tseq_lengths, tannotations)

    report_func[0](metrics_output_path, "TestConfusion")

    with open(join(metrics_output_path, "Metrics.txt"), 'w') as metrics_file:
        metrics_file.write(f"Model Accuracy = {score}\n")

    # save
    joblib.dump(ab_classifier_model, model_output_path) 
else:
    print(f"Skipping as already trained and tested: {join(metrics_output_path, 'Test-OverallClassificationStats.csv')}")

# load
# clf2 = joblib.load(model_output_path)
