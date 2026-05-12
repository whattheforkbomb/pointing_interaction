import sys
from os.path import isdir, realpath, dirname, basename, join, isfile
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

from pathlib import Path
from os import getpid, mkdir, listdir
from argparse import ArgumentParser
from datetime import datetime
import traceback
from collections import OrderedDict
import numpy as np
import pandas as pd
from rich.progress import Progress
from hmmlearn.hmm import GaussianHMM
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support
import matplotlib.pyplot as plt
import matplotlib as mpl

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import load_input_features, load_output_features, pad_tailing, fill_nan

### Developed with usage of Copilot

## Consts
# Number of states
# Mapping between state value and label
FULL_ID_TO_STATE = {
    0: "NULL",
    1: "LEFT_START",
    2: "LEFT_HOLD",
    3: "RIGHT_START",
    4: "RIGHT_HOLD"
}
FULL_POINTING_STATES = len(FULL_ID_TO_STATE)
# pointing phase features: 
#   "POINTING_PHASE", "POINTING_PHASE_NUMERIC", "IS_NULL_PHASE", "IS_START_PHASE", "IS_POINTING_PHASE", 
#   "HANDED_POINTING_PHASE_NUMERIC", "LEFT_POINTING_PHASE_NUMERIC", "LEFT_IS_NULL_PHASE", "LEFT_IS_START_PHASE", 
#   "LEFT_IS_POINTING_PHASE", "RIGHT_POINTING_PHASE_NUMERIC", "RIGHT_IS_NULL_PHASE", "RIGHT_IS_START_PHASE", 
#   "RIGHT_IS_POINTING_PHASE", "HANDED_IS_POINTING_PHASE"
FULL_OUTPUT_FEATURES = ["HANDED_POINTING_PHASE_NUMERIC"]
# Build a transition matrix; 1 for allowed transitions, 0 for forbidden.
FULL_transition_matrix = np.zeros((FULL_POINTING_STATES, FULL_POINTING_STATES), dtype=float)
FULL_transition_matrix[0, 0] = 1  # NA->NA
FULL_transition_matrix[0, 1] = 1  # NA->LEFT_START
FULL_transition_matrix[1, 1] = 1  # LEFT_START->LEFT_START
FULL_transition_matrix[1, 2] = 1  # LEFT_START->LEFT_HOLD
FULL_transition_matrix[2, 2] = 1  # LEFT_HOLD->LEFT_HOLD
FULL_transition_matrix[2, 0] = 1  # LEFT_HOLD->NA
FULL_transition_matrix[0, 3] = 1  # NA->RIGHT_START
FULL_transition_matrix[3, 3] = 1  # RIGHT_START->RIGHT_START
FULL_transition_matrix[3, 4] = 1  # RIGHT_START->RIGHT_HOLD
FULL_transition_matrix[4, 4] = 1  # RIGHT_HOLD->RIGHT_HOLD
FULL_transition_matrix[4, 0] = 1  # RIGHT_HOLD->NA

FULL_NP_ID_TO_STATE = {
    0: "NULL",
    1: "LEFT_HOLD",
    2: "RIGHT_HOLD"
}
FULL_NP_POINTING_STATES = len(FULL_NP_ID_TO_STATE)
FULL_NP_OUTPUT_FEATURES = ["HANDED_IS_POINTING_PHASE"]
FULL_NP_transition_matrix = np.zeros((FULL_NP_POINTING_STATES, FULL_NP_POINTING_STATES), dtype=float)
FULL_NP_transition_matrix[0, 0] = 1  # NA->NA
FULL_NP_transition_matrix[0, 1] = 1  # NA->LEFT_HOLD
FULL_NP_transition_matrix[1, 1] = 1  # LEFT_HOLD->LEFT_HOLD
FULL_NP_transition_matrix[1, 0] = 1  # LEFT_HOLD->NA
FULL_NP_transition_matrix[0, 2] = 1  # NA->RIGHT_HOLD
FULL_NP_transition_matrix[2, 2] = 1  # RIGHT_HOLD->RIGHT_HOLD
FULL_NP_transition_matrix[2, 0] = 1  # RIGHT_HOLD->NA

NSH_ID_TO_STATE = {
    0: "NULL",
    1: "START",
    2: "HOLD"
}
NSH_POINTING_STATES = len(NSH_ID_TO_STATE)
NSH_OUTPUT_FEATURES = ["POINTING_PHASE_NUMERIC"]
NSH_transition_matrix = np.zeros((NSH_POINTING_STATES, NSH_POINTING_STATES), dtype=float)
NSH_transition_matrix[0, 0] = 1  # NA->NA
NSH_transition_matrix[0, 1] = 1  # NA->START
NSH_transition_matrix[1, 1] = 1  # START->START
NSH_transition_matrix[1, 2] = 1  # START->HOLD
NSH_transition_matrix[2, 2] = 1  # HOLD->HOLD
NSH_transition_matrix[2, 0] = 1  # HOLD->NA

NP_ID_TO_STATE = {
    0: "NULL",
    1: "HOLD"
}
NP_POINTING_STATES = len(NP_ID_TO_STATE)
NP_OUTPUT_FEATURES = ["IS_POINTING_PHASE"]
NP_transition_matrix = np.zeros((NP_POINTING_STATES, NP_POINTING_STATES), dtype=float)
NP_transition_matrix[0, 0] = 1  # NA->NA
NP_transition_matrix[0, 1] = 1  # NA->HOLD
NP_transition_matrix[1, 1] = 1  # HOLD->HOLD
NP_transition_matrix[1, 0] = 1  # HOLD->NA

## Util Functions
def normalise_rows(mat, eps=1e-12):
    mat = mat.copy()
    mat[mat < eps] = 0.0
    row_sums = mat.sum(axis=1, keepdims=True)
    mat = mat / np.clip(row_sums, eps, None)
    return mat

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

    return (input_frame.loc[:, in_features].astype('float32').values, output_frame.astype('float32').values, sequence_length)

def segments_from_states(states):
    """
    Returns list of (state_id, start_idx, end_idx_exclusive)
    """
    out = []
    if len(states) == 0: return out
    s = states[0]
    start = 0
    for t in range(1, len(states)):
        if states[t] != s:
            out.append((s, start, t))
            s = states[t]
            start = t
    out.append((s, start, len(states)))
    return out

def pretty_segments(segments):
    return [(ID_TO_STATE[s], i, j) for s, i, j in segments]

def to_1d(y):
    """Accept (list of arrays) or single 1D array and return a single 1D array."""
    if isinstance(y, (list, tuple)):
        return np.concatenate([np.asarray(a).ravel() for a in y], axis=0)
    return np.asarray(y).ravel()

## Eval
def confusion_matrix(y_true, y_pred, n_classes):
    """Simple confusion matrix: rows = true class, cols = predicted class."""
    y_true = to_1d(y_true)
    y_pred = to_1d(y_pred)
    C = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        C[t, p] += 1
    return C

def per_state_prf(y_true, y_pred, n_classes, eps=1e-12):
    """
    Returns dicts for precision, recall, F1 per state.
    Precision_k = TP_k / (TP_k + FP_k)
    Recall_k    = TP_k / (TP_k + FN_k)
    F1_k        = 2 * P * R / (P + R)
    """
    C = confusion_matrix(y_true, y_pred, n_classes)  # rows=true, cols=pred
    TP = np.diag(C).astype(float)
    FP = C.sum(axis=0) - TP
    FN = C.sum(axis=1) - TP

    precision = (TP + eps) / (TP + FP + eps)
    recall    = (TP + eps) / (TP + FN + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)

    macro_f1 = np.nanmean(f1)
    micro_f1 = (2 * TP.sum()) / (2 * TP.sum() + FP.sum() + FN.sum() + eps)

    return dict(precision=precision, recall=recall, f1=f1,
                macro_f1=macro_f1, micro_f1=micro_f1, C=C)

def pretty_print_prf(metrics):
    logs = []
    precision = metrics['precision']; recall = metrics['recall']; f1 = metrics['f1']
    logs.append("Per-state precision / recall / F1:")
    for k in range(len(precision)):
        label = ID_TO_STATE.get(k, str(k))
        logs.append(f"  {label}: P={precision[k]:.3f}, R={recall[k]:.3f}, F1={f1[k]:.3f}")
    logs.append(f"\nMacro-F1: {metrics['macro_f1']:.3f}  |  Micro-F1: {metrics['micro_f1']:.3f}")

    print("\n".join(logs))
    return logs

def per_state_accuracy(y_true, y_pred, n_classes):
    """
    Per-state accuracy = correctly predicted frames for that state / total frames of that state (support).
    This is equivalent to per-class recall on frames.
    """
    C = confusion_matrix(y_true, y_pred, n_classes)
    support = C.sum(axis=1)   # frames per true class
    correct = np.diag(C)
    with np.errstate(divide='ignore', invalid='ignore'):
        acc_per_state = np.where(support > 0, correct / support, np.nan)
    overall_acc = correct.sum() / C.sum() if C.sum() > 0 else np.nan
    return acc_per_state, overall_acc, C

def pretty_print_per_state_accuracy(acc_per_state, overall_acc, C):
    logs = []
    logs.append("Confusion matrix (rows=true, cols=pred):")
    logs.append(str(C))
    logs.append("")
    logs.append("Per-state accuracy (recall):")
    for k, acc in enumerate(acc_per_state):
        label = ID_TO_STATE.get(k, str(k))
        logs.append(f"  {label}: {acc:.3f}" if np.isfinite(acc) else f"  {label}: n/a (no frames)")
    logs.append(f"\nOverall frame accuracy: {overall_acc:.3f}")
    print("\n".join(logs))
    return logs

def save_model(output_path, initial_distribution, normalised_transition_matrix, means, covariances):
    print(f"Saving model matrices to: {output_path}")
    np.savez(output_path, initial_distribution=initial_distribution, normalised_transition_matrix=normalised_transition_matrix, means=means, covariances=covariances)


## Model Training
def estimate_supervised_hmm_params(data_loader, class_weights,
                                   state_count, feature_count, transition_matrix, t_bar: Progress,
                                   covariance_type='diag',
                                   laplace=1.0, eps=1e-6):
    # sequences_X, sequences_y = list(zip(*sequences))
    
    # Start counts and transition counts (apply mask later)
    start_counts = np.zeros(state_count)
    transitions_count = np.zeros((state_count, state_count))
    
    # Emission stats
    counts = np.zeros(state_count)
    sums   = np.zeros((state_count, feature_count))

    if covariance_type == 'full':
        sumsq = np.zeros((state_count, feature_count, feature_count))
    else:
        sumsq = np.zeros((state_count, feature_count))  # diag
    
    print(f"HMM component shapes - Start Counts: {start_counts.shape}, transitions_count: {transitions_count.shape}, counts: {counts.shape}, sums: {sums.shape}, transition_matrix: {transition_matrix.shape}, state_count: {state_count}, covariance_type: {covariance_type}")

    t_task = t_bar.add_task(f"Processing Transitions in Data", total=len(data_loader))
    for X, y, size, metadata, dropped in data_loader:
        samples = X.to("cpu").numpy()[0, ...] # remove batch dimension
        labels = y.to("cpu").int().numpy()[0, ...] # remove batch and output dim (as only returning one value)
        # print(samples)
        # print(labels)
        # print(f"data shapes: {samples.shape}, {labels.shape}")
        assert samples.shape[0] == labels.shape[0]

        ## Tracking which classes from which sequences start (prob)
        start_counts[labels[0]] += class_weights[labels[0]]

        # transitions
        ## how states evolve over time (e.g. when in a given state, which state is it likely to move to)
        for t in range(len(labels) - 1):
            i, j = labels[t], labels[t+1]
            transitions_count[i, j] += class_weights[i]

        # emissions
        for k in range(state_count):
            w = class_weights[k]
            mask = (labels[:, 0] == k)
            # print(f"Mask: {mask}")
            if mask.any():
                Xk = samples[mask, :]
                # print(f"Xk: {Xk.shape}\nsums: {sums.shape}")
                # print(f"Xk sum: {Xk.sum(axis=0).shape}")
                counts[k] += w*Xk.shape[0]
                sums[k]   = sums[k] + (w*Xk.sum(axis=0))
                if covariance_type == 'full':
                    sumsq[k] += w*np.einsum('ti,tj->ij', Xk, Xk)
                else:
                    sumsq[k] += w*(Xk**2).sum(axis=0)
        t_bar.advance(t_task)
    
    print("Computing transitions")
    # Start probs with Laplace smoothing
    pi = (start_counts + laplace) / (start_counts.sum() + laplace * state_count)
    
    # Transition matrix with mask + Laplace on allowed only
    A = transitions_count.copy()
    print(f"HMM component shapes - A: {A.shape} - transitions count copy")
    # add Laplace smoothing ONLY to allowed transitions
    A += laplace * transition_matrix
    print(f"HMM component shapes - A: {A.shape} - add laplace * transition matrix masking")
    # zero-out forbidden transitions
    A *= transition_matrix
    print(f"HMM component shapes - A: {A.shape} - zero out masked transitions")
    # normalize rows
    A = normalise_rows(A)
    print(f"HMM component shapes - A: {A.shape} - normalised")
    
    print("Computing Emissions")
    # Emissions
    ## derive a multidimensional gaussian for the given state observations
    mus = np.zeros((state_count, feature_count))
    if covariance_type == 'full':
        covs = np.zeros((state_count, feature_count, feature_count))
    else:
        covs = np.zeros((state_count, feature_count))
    
    for k in range(state_count):
        if counts[k] == 0:
            # fallback if a state didn't appear
            mus[k] = 0.0
            if covariance_type == 'full':
                covs[k] = np.eye(feature_count)
            else:
                covs[k] = np.ones(feature_count)
            continue
        mus[k] = sums[k] / counts[k]
        if covariance_type == 'full':
            Exx = sumsq[k] / counts[k]
            cov = Exx - np.outer(mus[k], mus[k])
            cov += np.eye(feature_count) * eps
            covs[k] = cov
        else:
            Ex2 = sumsq[k] / counts[k]
            var = np.maximum(Ex2 - mus[k]**2, eps)
            covs[k] = var
    
    print(f"HMM component shapes - mus: {mus.shape}, pi: {pi.shape}, A: {A.shape}, covs: {covs.shape}")

    return pi, A, mus, covs

def make_hmm_from_supervised(pi, A, mus, covs, covariance_type='diag'):
    model = GaussianHMM(
        n_components=len(pi),
        covariance_type=covariance_type,
        init_params='', params=''  # do not overwrite our estimates
    )
    model.startprob_ = pi
    model.transmat_  = A
    model.means_     = mus
    model.covars_    = covs
    return model

## Use Model
def viterbi_decode(model, X):
    logprob, states = model.decode(X, algorithm='viterbi')
    return logprob, states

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

## Program Start
data_cache = OrderedDict()
parser = ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",   help="Path to directory containing training data.")
parser.add_argument("-i", "--input_features",           type=Path, nargs="?",   help="Paths to files containing input features",        default=None)
parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing output features",         default=None)
parser.add_argument("-e", "--export_dir",               type=Path, nargs="?",   help="Path to directory to save checkpoints",           default=None)
parser.add_argument("-1", "--one_handed",               default=False, action='store_const', const=True, help="Restrict data to just one handed")
parser.add_argument("-c", "--cache_limit",              type=int,               help="Size of cache for trial data.",                   default=6000)
parser.add_argument("--checkpoint",                     type=Path, nargs="?",   help="Paths to files containing input features",        default=None)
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

output_path = join(args.export_dir, f"HMM_{timestamp}")
if not isdir(output_path):
    mkdir(output_path)
model_output_path = join(output_path, "model.npz")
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

# Update these based on the intended IO
match len(output_weights):
    case 5:
        POINTING_STATES = FULL_POINTING_STATES
        ID_TO_STATE = FULL_ID_TO_STATE
        OUTPUT_FEATURES = FULL_OUTPUT_FEATURES
        transition_matrix = FULL_transition_matrix
    case 3 if output_features == "POINTING_PHASE_NUMERIC":
        POINTING_STATES = NSH_POINTING_STATES
        ID_TO_STATE = NSH_ID_TO_STATE
        OUTPUT_FEATURES = NSH_OUTPUT_FEATURES
        transition_matrix = NSH_transition_matrix
    case 3:
        POINTING_STATES = FULL_NP_POINTING_STATES
        ID_TO_STATE = FULL_NP_ID_TO_STATE
        OUTPUT_FEATURES = FULL_OUTPUT_FEATURES
        transition_matrix = FULL_NP_transition_matrix
    case _:
        POINTING_STATES = NP_POINTING_STATES
        ID_TO_STATE = NP_ID_TO_STATE
        OUTPUT_FEATURES = NP_OUTPUT_FEATURES
        transition_matrix = NP_transition_matrix

# input_feature_path = "D:/TRAD_ML_FEATURES/position_motion.txt"
sample_rate = 5
window_size = 300 // sample_rate
expected_trial_length = 450
trials = train_trials | validate_trials
train_dataset_builder = PointingDatasetBuilder(
    training_data_dirs, 
    data_cache,
    lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, OUTPUT_FEATURES, expected_trial_length, log=None, phase_frame_indices=phase_frame_indices),
    lambda df, trial_key: get_features(df, input_features, OUTPUT_FEATURES, None, -1, sample_rate), 
    -1, 
    window_size,
    cache_limit,
    frame_restrictions=PointingDatasetBuilder.ANY_PHASE,
    sample_rate=sample_rate,
    trials=train_trials | validate_trials
)
collate_func = lambda data_tuple: PointingDataset.collate(data_tuple, expected_trial_length//sample_rate, window_size, -1)

train_dataset = None
with Progress() as p_bar: 
    train_dataset, train_dataset_breakdown, __ignore = train_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
    # dataset_breakdown_ppstr = json.dumps(train_dataset_breakdown, indent=1)
    print(f"Training Dataset breakdown:\n{train_dataset_breakdown}")

if train_dataset is None:
    print("Unable to successfully load the dataset")
    exit(1)

def train_hmm(dataset, train_indices, validate_indices, fields, collate_func, p_bar, fold_idx=None, lpocv_queue=None):
    try:
        print(f"{f'  {fold_idx} | ' if fold_idx is not None else ''}Estimating HMM parameters")
        initial_distribution, normalised_transition_matrix, means, covariances = estimate_supervised_hmm_params(
            DataLoader(dataset, 1, sampler=SubsetRandomSampler(train_indices), collate_fn=collate_func), output_weights, state_count=POINTING_STATES, feature_count=len(input_features), transition_matrix = transition_matrix, t_bar=p_bar
        )
        print(f"{f'  {fold_idx} | ' if fold_idx is not None else ''}Creating HMM from parameters")
        hmm_model = make_hmm_from_supervised(
            initial_distribution, normalised_transition_matrix, means, covariances
        )
        if fold_idx is not None:
            lpocv_queue.put((fold_idx, validate_indices, hmm_model))
        else:
            return hmm_model
    except Exception as ex:
        if fold_idx is not None:
            lpocv_queue.put((fold_idx, None, ex))
        else:
            return None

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

lpocv_queue = Queue()
lpocv_fold_count = 3
confusion_matrix_list = []
with Progress(transient=True) as p_bar:
    cv_folds = train_dataset.nested_leavepout_split(
        lpocv_fold_count, 
        lambda a: a[PointingDatasetBuilder.DATASET_ID],
        lambda a: a[PointingDatasetBuilder.PARTICIPANT],
        p_bar=p_bar
    )
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [
            executor.submit(train_hmm, train_dataset, train_indices, validate_indices, fields, collate_func, p_bar, fold_idx, lpocv_queue)
            for fold_idx, (train_indices, validate_indices, fields) in enumerate(cv_folds)
        ]
        for future in as_completed(futures):
            while not lpocv_queue.empty():
                fold_idx, validate_indices, hmm_model = lpocv_queue.get()
                if validate_indices is None:
                    print(f"LPOCV Fold {fold_idx} could not be performed:\n{''.join(traceback.format_exception(hmm_model))}")
                else:
                    print("Testing model")
                    test_loader = DataLoader(train_dataset, 1, sampler=SubsetRandomSampler(validate_indices), collate_fn=collate_func)
                    # save_model(model_output_path, initial_distribution, normalised_transition_matrix, means, covariances)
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
                    t_task = p_bar.add_task(f"  {fold_idx} | Evaluating Model on Testing Data.", total=len(test_loader))

                    for i, tdata in enumerate(test_loader):
                        tinputs, tlabels, tseq_lengths, tannotations, dropped = tdata
                        logprob, tpredict = viterbi_decode(hmm_model, tinputs.cpu().numpy().squeeze(axis=0))
                        unpacked_lengths = tseq_lengths.cpu().numpy() if tseq_lengths is not None else (np.zeros_like(tannotations, dtype=int) + int(tlabels.shape[1]))

                        report_func[1](tlabels.cpu().numpy().squeeze(), tpredict, unpacked_lengths, tannotations)
                        p_bar.advance(t_task, advance=1)
                    report_func[0](output_path, f"LPOCV_{fold_idx}-Test")

print("Estimating HMM parameters")
with Progress(transient=True) as p_bar:
    initial_distribution, normalised_transition_matrix, means, covariances = estimate_supervised_hmm_params(
        DataLoader(train_dataset, 1, collate_fn=collate_func), output_weights, state_count=POINTING_STATES, feature_count=len(input_features), transition_matrix = transition_matrix, t_bar=p_bar
    )

print("Creating HMM from parameters")
hmm_model = make_hmm_from_supervised(
    initial_distribution, normalised_transition_matrix, means, covariances
)

save_model(model_output_path, initial_distribution, normalised_transition_matrix, means, covariances)

print("Testing model")
test_dataset_builder = PointingDatasetBuilder(
    training_data_dirs, 
    data_cache,
    lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, OUTPUT_FEATURES, expected_trial_length, log=None, phase_frame_indices=phase_frame_indices),
    lambda df, trial_key: get_features(df, input_features, OUTPUT_FEATURES, window_size, -1, sample_rate), 
    -1, 
    window_size,
    cache_limit,
    frame_restrictions=PointingDatasetBuilder.ANY_PHASE,
    sample_rate=sample_rate,
    trials=test_trials
)

test_dataset = None
with Progress() as p_bar: 
    test_dataset, test_dataset_breakdown, __ignore = test_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
    # dataset_breakdown_ppstr = json.dumps(test_dataset_breakdown, indent=1)
    print(f"Testing Dataset breakdown:\n{test_dataset_breakdown}")
if test_dataset is None:
    print("Unable to successfully load the dataset")
    exit(1)

confusion_matrix_list = []
if not isfile(join(output_path, "Test-OverallClassificationStats.csv")):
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

    test_loader = DataLoader(test_dataset, 1, collate_fn=collate_func)
    with Progress() as p_bar:
        t_task = p_bar.add_task(f"  | Evaluating Model on Testing Data.", total=len(test_loader))

        for i, tdata in enumerate(test_loader):
            tinputs, tlabels, tseq_lengths, tannotations, dropped = tdata
            logprob, tpredict = viterbi_decode(hmm_model, tinputs.cpu().numpy().squeeze(axis=0))
            unpacked_lengths = tseq_lengths.cpu().numpy() if tseq_lengths is not None else (np.zeros_like(tannotations, dtype=int) + int(tlabels.shape[1]))

            report_func[1](tlabels.cpu().numpy().squeeze(), tpredict, unpacked_lengths, tannotations)
            p_bar.advance(t_task, advance=1)

    report_func[0](output_path, "Test")
else:
    print(f"HMM model already trained and evaluated: {join(output_path, 'Test-OverallClassificationStats.csv')}")
        

# # batch_size = len(test_indices) // 50
# # if batch_size < 1:
# #     batch_size = 1
# # for x_test, y_test, size, meta in test_subset:
# x_test, y_test, annotations = list(zip(*test_subset))
# # print(x_test)
# # print("Batch shapes", x_test.shape, y_test.shape)
# x_test = np.vstack(x_test)
# y_test = np.vstack(y_test).astype(int)
# print("Stacked shapes", x_test.shape, y_test.shape)
# # print(x_test)
# logprob, y_hat = viterbi_decode(hmm_model, x_test)
# true_pos = (y_hat.ravel() == y_test.ravel())
# logs = []
# overall_accuracy = f"Frame accuracy: {true_pos.mean()}"
# logs.append(overall_accuracy)
# print(f"{overall_accuracy}, true_pos size: {true_pos.shape}")
# # print("Segments:", pretty_segments(segments_from_states(y_hat)))

# # Single sequence:
# acc_per_state, overall_acc, C = per_state_accuracy(y_test, y_hat, POINTING_STATES)
# state_accuracy = pretty_print_per_state_accuracy(acc_per_state, overall_acc, C)
# logs.extend(state_accuracy)

# metrics = per_state_prf(y_test, y_hat, POINTING_STATES)
# prf = pretty_print_prf(metrics)
# logs.extend(prf)
# with open(metrics_output_path, 'w') as metrics_file:
#     metrics_file.write("\n".join(logs))

