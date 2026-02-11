import sys
from os.path import isfile, realpath, dirname
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

from datetime import datetime
import traceback
from collections import OrderedDict
import numpy as np
import pandas as pd
from rich.progress import Progress
from hmmlearn.hmm import GaussianHMM
from torch.utils.data import DataLoader, SubsetRandomSampler

from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder

# Developed with usage of Copilot
# Number of states
FULL_POINTING_STATES = 5
# Mapping between state value and label
FULL_ID_TO_STATE = {
    0: "NULL",
    1: "LEFT_START",
    2: "LEFT_HOLD",
    3: "RIGHT_START",
    4: "RIGHT_HOLD"
}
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

FULL_NP_POINTING_STATES = 3
FULL_NP_ID_TO_STATE = {
    0: "NULL",
    1: "LEFT_HOLD",
    2: "RIGHT_HOLD"
}
NSH_OUTPUT_FEATURES = ["IS_POINTING_PHASE"]
FULL_NP_transition_matrix = np.zeros((FULL_NP_POINTING_STATES, FULL_NP_POINTING_STATES), dtype=float)
FULL_NP_transition_matrix[0, 0] = 1  # NA->NA
FULL_NP_transition_matrix[0, 1] = 1  # NA->LEFT_HOLD
FULL_NP_transition_matrix[1, 1] = 1  # LEFT_HOLD->LEFT_HOLD
FULL_NP_transition_matrix[1, 0] = 1  # LEFT_HOLD->NA
FULL_NP_transition_matrix[0, 2] = 1  # NA->RIGHT_HOLD
FULL_NP_transition_matrix[2, 2] = 1  # RIGHT_HOLD->RIGHT_HOLD
FULL_NP_transition_matrix[2, 0] = 1  # RIGHT_HOLD->NA

NSH_POINTING_STATES = 3
NSH_ID_TO_STATE = {
    0: "NULL",
    1: "START",
    2: "HOLD"
}
NSH_OUTPUT_FEATURES = ["IS_POINTING_PHASE"]
NSH_transition_matrix = np.zeros((NSH_POINTING_STATES, NSH_POINTING_STATES), dtype=float)
NSH_transition_matrix[0, 0] = 1  # NA->NA
NSH_transition_matrix[0, 1] = 1  # NA->START
NSH_transition_matrix[1, 1] = 1  # START->START
NSH_transition_matrix[1, 2] = 1  # START->HOLD
NSH_transition_matrix[2, 2] = 1  # HOLD->HOLD
NSH_transition_matrix[2, 0] = 1  # HOLD->NA

NP_POINTING_STATES = 2
NP_ID_TO_STATE = {
    0: "NULL",
    1: "HOLD"
}
NP_OUTPUT_FEATURES = ["IS_POINTING_PHASE"]
NP_transition_matrix = np.zeros((NP_POINTING_STATES, NP_POINTING_STATES), dtype=float)
NP_transition_matrix[0, 0] = 1  # NA->NA
NP_transition_matrix[0, 1] = 1  # NA->HOLD
NP_transition_matrix[1, 1] = 1  # HOLD->HOLD
NP_transition_matrix[1, 0] = 1  # HOLD->NA


# Update these based on the intended IO
POINTING_STATES = FULL_POINTING_STATES
ID_TO_STATE = FULL_ID_TO_STATE
OUTPUT_FEATURES = FULL_OUTPUT_FEATURES
transition_matrix = FULL_transition_matrix

def normalize_rows(mat, eps=1e-12):
    mat = mat.copy()
    mat[mat < eps] = 0.0
    row_sums = mat.sum(axis=1, keepdims=True)
    # Avoid divide-by-zero: if a row has all zeros (shouldn't happen with our mask), make it uniform over allowed
    for i in range(mat.shape[0]):
        if row_sums[i, 0] <= eps:
            # distribute uniformly among allowed transitions
            allowed = (mat[i] == 0)  # but currently all are zero; rebuild via mask if needed
    mat = mat / np.clip(row_sums, eps, None)
    return mat


def estimate_supervised_hmm_params(data_loader,
                                   state_count, feature_count, transition_matrix, 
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
    
    for X, y, size, metadata in data_loader:
        samples = X.numpy()[0,...]
        labels = y.numpy()[0,...]
        # print(f"data shapes: {samples.shape}, {labels.shape}")
        assert samples.shape[0] == labels.shape[0]
        start_counts[labels[0]] += 1
        # transitions
        for t in range(len(labels) - 1):
            i, j = labels[t], labels[t+1]
            transitions_count[i, j] += 1
        # emissions
        for k in range(state_count):
            mask = (labels[:, 0] == k)
            # print(f"Mask: {mask}")
            if mask.any():
                Xk = samples[mask, :]
                # print(f"Xk: {Xk.shape}\nsums: {sums.shape}")
                # print(f"Xk sum: {Xk.sum(axis=0).shape}")
                counts[k] += Xk.shape[0]
                sums[k]   = sums[k] + Xk.sum(axis=0)
                if covariance_type == 'full':
                    sumsq[k] += np.einsum('ti,tj->ij', Xk, Xk)
                else:
                    sumsq[k] += (Xk**2).sum(axis=0)
    
    # Start probs with Laplace smoothing
    pi = (start_counts + laplace) / (start_counts.sum() + laplace * state_count)
    
    # Transition matrix with mask + Laplace on allowed only
    A = transitions_count.copy()
    # add Laplace smoothing ONLY to allowed transitions
    A += laplace * transition_matrix
    # zero-out forbidden transitions
    A *= transition_matrix
    # normalize rows
    A = normalize_rows(A)
    
    # Emissions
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
        # encoded_phase[(phase[:] != "HOLD_PHASE") & (phase[:] != "START_PHASE")] = 0
        # encoded_phase[(phase[:] == "START_PHASE")] = 1
        encoded_phase[(phase[:] != "HOLD_PHASE")] = 0
        encoded_phase[(phase[:] == "HOLD_PHASE")] = 1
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


def viterbi_decode(model, X):
    print(X.shape)
    logprob, states = model.decode(X, algorithm='viterbi')
    return logprob, states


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

def confusion_matrix_3(y_true, y_pred, n_classes=3):
    """Simple confusion matrix: rows = true class, cols = predicted class."""
    y_true = to_1d(y_true)
    y_pred = to_1d(y_pred)
    C = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        C[t, p] += 1
    return C


def per_state_prf(y_true, y_pred, n_classes=3, eps=1e-12):
    """
    Returns dicts for precision, recall, F1 per state.
    Precision_k = TP_k / (TP_k + FP_k)
    Recall_k    = TP_k / (TP_k + FN_k)
    F1_k        = 2 * P * R / (P + R)
    """
    C = confusion_matrix_3(y_true, y_pred, n_classes)  # rows=true, cols=pred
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


def per_state_accuracy(y_true, y_pred, n_classes=3):
    """
    Per-state accuracy = correctly predicted frames for that state / total frames of that state (support).
    This is equivalent to per-class recall on frames.
    """
    C = confusion_matrix_3(y_true, y_pred, n_classes)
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

data_cache = OrderedDict()
input_feature_path = "D:/OneDrive - University of Bath/casual_pointing/interaction_study/training/pointing_dataset/TRAD_ML_FEATURES/motion.txt"
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = f"D:/OneDrive - University of Bath/casual_pointing/interaction_study/training/hmm_models/HMM_{timestamp}.npz"
input_features = []
if isfile(input_feature_path):
    with open(input_feature_path, 'r') as input_features_file:
        for line in input_features_file:
            input_features.append(line.rstrip("\n"))
if len(input_features) < 1:
    print(f"Not input features found at: {input_feature_path}")
    exit(2)
output_features = ["POINTING_PHASE"]
training_data_dir = "D:/OLDPointingData/AUGMENTED"
annotations_file = "D:/OLDPointingData/Annotations.json"
cache_limit = 12000
resample = 5 # 20Hz
window_size = 20
expected_sequence_length = 350
dataset_builder = PointingDatasetBuilder(
    training_data_dir, 
    annotations_file, 
    data_cache,
    lambda df, trial_key: fill_nan(df, input_features, output_features, expected_sequence_length),
    lambda df, trial_key: get_features(df, input_features, output_features, None), 
    window_size=window_size, 
    cache_limit=cache_limit,
    sample_rate=resample
)

dataset = None
with Progress() as p_bar: 
    dataset = dataset_builder.build(progress_bar=p_bar)

if dataset is None:
    print("Unable to successfully load the dataset")
    exit(1)

# split dataset 80:20, to get train - test subsets
# Additionally, stratify the data so that the same ratio of hand pointing behaviours are seen
train_indices, test_indices = next(dataset.train_test_split(0.8, [
    lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1]
    # lambda a: "TRUE" if a[PointingDatasetBuilder.DOMINANT_HAND] == a[PointingDatasetBuilder.POINTING_HAND] else "FALSE"
]))

test_subset = [(dataset[i][0], dataset[i][1]) for i in test_indices]
train_subset = DataLoader(dataset, 1, sampler=SubsetRandomSampler(train_indices))# [0:50]))
# test_subset = DataLoader(dataset, 1, sampler=SubsetRandomSampler(test_indices))# [0:50]))

print("Estimating HMM parameters")
initial_distribution, normalised_transition_matrix, means, covariances = estimate_supervised_hmm_params(
    train_subset, state_count=POINTING_STATES, feature_count=len(input_features), transition_matrix = transition_matrix
)

print("Creating HMM from parameters")
hmm_model = make_hmm_from_supervised(
    initial_distribution, normalised_transition_matrix, means, covariances
)

save_model(output_path, initial_distribution, normalised_transition_matrix, means, covariances)
del train_subset

print("Testing model")
# batch_size = len(test_indices) // 50
# if batch_size < 1:
#     batch_size = 1
# test_subset = DataLoader(dataset, 1, sampler=SubsetRandomSampler(test_indices))# [0:50]))
# for x_test, y_test, size, meta in test_subset:
x_test, y_test = list(zip(*test_subset))
# print(x_test)
# print("Batch shapes", x_test.shape, y_test.shape)
x_test = np.vstack(x_test)
y_test = np.vstack(y_test)
print("Stacked shapes", x_test.shape, y_test.shape)
# print(x_test)
logprob, y_hat = viterbi_decode(hmm_model, x_test)
true_pos = (y_hat.ravel() == y_test.ravel())
logs = []
overall_accuracy = f"Frame accuracy: {true_pos.mean()}"
logs.append(overall_accuracy)
print(f"{overall_accuracy}, true_pos size: {true_pos.shape}")
# print("Segments:", pretty_segments(segments_from_states(y_hat)))


# Single sequence:
# y_true, y_pred are shape (T,)
acc_per_state, overall_acc, C = per_state_accuracy(y_test, y_hat)
state_accuracy = pretty_print_per_state_accuracy(acc_per_state, overall_acc, C)
logs.extend(state_accuracy)

# # Multiple sequences:
# # y_true_list = [y_true_seq1, y_true_seq2, ...]
# # y_pred_list = [y_pred_seq1, y_pred_seq2, ...]
# acc_per_state, overall_acc, C = per_state_accuracy(y_true_list, y_pred_list)
# pretty_print_per_state_accuracy(acc_per_state, overall_acc, C)

metrics = per_state_prf(y_test, y_hat, n_classes=3)
prf = pretty_print_prf(metrics)
logs.extend(prf)
with open(f'{output_path.split(".")[0]}_Metrics.txt', 'w') as metrics_file:
    metrics_file.write("\n".join(logs))