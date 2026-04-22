import sys
from os.path import isdir, realpath, dirname, basename, join
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

from pathlib import Path
from os import getpid, mkdir, listdir
from argparse import ArgumentParser
from datetime import datetime
from collections import OrderedDict
import numpy as np
import pandas as pd
from rich.progress import Progress
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support
import matplotlib.pyplot as plt
import matplotlib as mpl
import scipy.ndimage as sn
from scipy.signal import find_peaks

from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import load_input_features, load_output_features, pad_tailing, fill_nan

# How to extract features and labels from the data
def get_features(dataframe, in_features, out_features, expected_sequence_length, cadence=1, log=None):
    # shape_logs = []
    # # filtered_dataframe = dataframe
    # shape_logs.append(f"Original dataframe shape {dataframe.shape}")
    # get class indexes from the single pointing phase column. Change to an N x C vector (where C is number of classes) with rows containing class probabilities if trying to predict likely class rather than specific class. Our data doesn't quite suit that, as we don't have fuzzy labels.
    
    sequence_length = dataframe.shape[0]
    # drop nan frames if we're expecting a fixed-length input (LSTM)
    if expected_sequence_length is not None:
        filtered_dataframe = dataframe.loc[~dataframe[in_features].isnull().any(axis=1), :]

        sequence_length = filtered_dataframe.shape[0]
    else:
        filtered_dataframe = dataframe

    output_frame = filtered_dataframe.loc[:, out_features]
    output_frame = output_frame.astype('float32')

    input_frame = filtered_dataframe.loc[:, in_features].astype('float32')
    
    # We want to pad the leading frames since we want to predict the last n valid frames
    if expected_sequence_length is not None and sequence_length < expected_sequence_length:
        input_frame = pad_tailing(input_frame, expected_sequence_length, index_cadence=cadence)
        output_frame = pad_tailing(output_frame, expected_sequence_length, index_cadence=cadence)
    
    # Only want to throw an error if the predicted frames is the window size.
    if input_frame.shape[0] != output_frame.shape[0]:
        return None, None, None
    
    # print(input_frame.dtypes, output_frame.dtypes)
    nan_input_cols = np.any(np.isnan(input_frame), axis=0)
    nan_output_cols = np.any(np.isnan(output_frame), axis=0)
    if np.any(nan_input_cols) or np.any(nan_output_cols):
        return None, None, None
    
    invalid_frame_for_batch = False
    if expected_sequence_length is not None and input_frame.shape[0] > expected_sequence_length:
        invalid_frame_for_batch = True
    if (expected_sequence_length is not None and output_frame.shape[0] > expected_sequence_length):
        invalid_frame_for_batch = True
    
    if invalid_frame_for_batch:
        return None, None, None
    
    input_frame = input_frame.loc[:, in_features].astype('float32').values
    if input_frame.shape[1] > 0:
        input_frame = input_frame = np.sum(np.abs(input_frame), axis=1)
    output_frame = output_frame.astype('float32').values

    return (input_frame, output_frame, sequence_length)

## Model Training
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

def plot_phase_confusion_matrix(plot_dir, idx, plots):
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
    overall_stats = ["Class,Behaviour,Precision,Recall,MacroF1-Score"]
    (name, class_size, output_matrix, _) = plots
    fig, axes = plt.subplots(ncols=len(output_matrix), nrows=1, figsize=(16,9), sharex=True, sharey=True)
    fig.suptitle("Phase Confusion Matrices")
    class_labels = ["NULL", "LEFT_START", "LEFT_HOLD", "RIGHT_START", "RIGHT_HOLD"]
    match class_size:
        case 1:
            class_labels = ["NULL", "POINTING"]
        case 3 if "POINTING_PHASE_NUMERIC" in name:
            class_labels = ["NULL", "START", "HOLD"]
        case 3 if not "POINTING_PHASE_NUMERIC" in name:
            class_labels = ["NULL", "LEFT_POINTING", "RIGHT_POINTING"]
        case 5:
            class_labels = ["NULL", "LEFT_START", "LEFT_HOLD", "RIGHT_START", "RIGHT_HOLD"]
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
            conf_mat.plot(ax=ax, colorbar=False, cmap=cmap, im_kw={'cmap': cmap, 'norm': norm}, xticks_rotation='vertical')
            prec, recall, fscore, _ = precision_recall_fscore_support(
                output_matrix[k]["ACTUAL"], 
                output_matrix[k]["PREDICTION"], 
                labels=[i for i in range(len(class_labels))], 
                average='macro'
            )
            overall_stats.append(f"{name},{k},{prec},{recall},{fscore}")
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

    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, cax=None, orientation='vertical', location='right', fraction=.1)

    # Log Stats
    with open(join(plot_dir, f"{idx}-OverallClassificationStats.csv"), 'w') as overall_err_stats_file:
        overall_err_stats_file.write("\n".join(overall_stats))

    fig.savefig(join(plot_dir, f"{idx}-ConfusionMatrix.png"))
    plt.close(fig)

def estimate_gesture_window(data_arr, low_pass_threshold=0.2, peak_threshold=(None, None), distance=25, prominence=(0.5, 5)):
    """
        Estimate when pointing occurs (or at least a gesture), from a rest pose, through peak detection over a 4s window
        low_pass_threshold: After smoothing the data, drop any values below this threshold to 0.
        peak_threshold: Minimum height for a peak to be considered, can be ignored if None
        distance: Minimum distance between peaks (in frames)
        prominence: Only accept peaks that are prominently distinguished from nearby peaks.
    """
    smoothed_motion = sn.uniform_filter1d(data_arr, 20) # motion_df.values
    smoothed_motion[smoothed_motion < low_pass_threshold] = .0

    spike_filter = np.abs(smoothed_motion - np.roll(smoothed_motion, 1)) > 1
    spike_filter[0] = False
    spike_filter[-1] = False
    smoothed_motion[spike_filter] = .0
    peaks, peak_props = find_peaks(smoothed_motion, height=peak_threshold, distance=distance, prominence=prominence)

    if peaks.shape[0] > 0:
        median = np.median(peak_props['peak_heights'])
        # remove peaks that are below the median peak height, ideally keeping only the most prominent peaks
        if peaks.shape[0] > 2:
            filter = peak_props['peak_heights'] >= median
            peak_props = { key: value[filter] for key, value in peak_props.items() }
            peaks = peaks[filter]
    
    # No labelling is performed here, we only track the 'windows' extracted from the trial.
    windows = (peaks, np.array([], dtype=np.int32) if "left_bases" not in peak_props else peak_props["left_bases"], np.array([], dtype=np.int32) if "right_bases" not in peak_props else peak_props["right_bases"])

    return windows

## Program Start
data_cache = OrderedDict()
parser = ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",   help="Path to directory containing training data.")
parser.add_argument("-i", "--input_features",           type=Path, nargs="?",   help="Paths to files containing input features",        default=None)
parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing output features",         default=None)
parser.add_argument("-e", "--export_dir",               type=Path, nargs="?",   help="Path to directory to save checkpoints",           default=None)
parser.add_argument("-1", "--one_handed",               default=False, action='store_const', const=True, help="Restrict data to just one handed")
parser.add_argument("-c", "--cache_limit",              type=int,               help="Size of cache for trial data.",                   default=6000)
parser.add_argument("-r", "--resample",                 type=int,  nargs="?",   help="Factor with which to downsample data.",           default=None)
args = parser.parse_args()

input_feature_path = args.input_features
input_features = load_input_features(input_feature_path, False)
if len(input_features) < 1:
    print(f"Not input features found at: {input_feature_path}")
    exit(2)

output_feature_list = load_output_features(args.output_features, classification=True)
if len(output_feature_list) < 1:
    parser.exit(1, f"Unable to locate output features at given path: {args.output_features}")

if args.export_dir is None or not isdir(args.export_dir):
    print("Export dir not given.")
    parser.print_help()
    exit(1)

output_features = [x[0] for x in output_feature_list][0]

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

output_path = join(args.export_dir, f"PeakDetection_{timestamp}")
if not isdir(output_path):
    mkdir(output_path)
# model_output_path = join(output_path, "model.npz")
dataset_builder_logfile = join(output_path, "dataset_builder_logs.tsv")

training_data_dirs = args.training_data_dir
cache_limit = args.cache_limit

trials = PointingDatasetBuilder.__fetchtrials__(
    training_data_dirs,
    restrictions=None if not args.one_handed else lambda _, trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT"#, 
    # limit=1000
)
train_trials, validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
    trials, 0.3, 
    lambda a: a[PointingDatasetBuilder.DATASET_ID],
    lambda a: a[PointingDatasetBuilder.PARTICIPANT]
)

sample_rate = args.resample
window_size = 450 // sample_rate
expected_trial_length = 450
trials = train_trials | validate_trials
train_dataset_builder = PointingDatasetBuilder(
    training_data_dirs, 
    data_cache,
    lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=None, phase_frame_indices=phase_frame_indices),
    lambda df, trial_key: get_features(df, input_features, output_features, window_size, -1, sample_rate), 
    -1, 
    window_size,
    cache_limit,
    frame_restrictions=PointingDatasetBuilder.CONTAINS_GESTURE,
    sample_rate=sample_rate,
    trials=trials
)

train_dataset = None
with Progress() as p_bar: 
    train_dataset, train_dataset_breakdown, __ignore = train_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
    # dataset_breakdown_ppstr = json.dumps(train_dataset_breakdown, indent=1)
    print(f"Training Dataset breakdown:\n{train_dataset_breakdown}")

if train_dataset is None:
    print("Unable to successfully load the dataset")
    exit(1)

print("Running peak detection")
trial_windows = []

with Progress() as t_bar: 
    t_task = t_bar.add_task("Running Peak Detection over trials", total=len(train_dataset))
    for trial_idx in range(len(train_dataset)):
        trial_input, trial_labels, annotations, sequence_lengths = train_dataset[trial_idx]

        
        t_bar.advance(t_task, 1)
    

print("Testing model")
confusion_matrix_list = []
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

test_dataset_builder = PointingDatasetBuilder(
    training_data_dirs, 
    data_cache,
    lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=None, phase_frame_indices=phase_frame_indices),
    lambda df, trial_key: get_features(df, input_features, output_features, window_size, -1, sample_rate), 
    -1, 
    window_size,
    cache_limit,
    frame_restrictions=PointingDatasetBuilder.CONTAINS_GESTURE,
    sample_rate=sample_rate,
    trials=test_trials
)
report_func = (
    lambda plot_dir, idx, cm=confusion_matrix_list: plot_phase_confusion_matrix(plot_dir, idx, cm),
    lambda labels, predictions, sequence_lengths, annotations, cm=confusion_matrix_list: build_phase_confusion_matrix(labels, predictions, sequence_lengths, annotations, cm),
)

test_dataset = None
with Progress() as p_bar: 
    test_dataset, test_dataset_breakdown, __ignore = test_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
    print(f"Testing Dataset breakdown:\n{test_dataset_breakdown}")
if test_dataset is None:
    print("Unable to successfully load the dataset")
    exit(1)

with Progress() as p_bar:
    t_task = p_bar.add_task(f"  | Evaluating Model on Testing Data.", total=len(test_dataset))

    

report_func[0](output_path, "Test")
