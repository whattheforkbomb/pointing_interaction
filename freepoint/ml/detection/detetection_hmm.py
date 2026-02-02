from collections import OrderedDict
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from freepoint.ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder


# Developed with usage of Copilot

POINTING_STATES = 3

# Build a transition matrix; 1 for allowed transitions, 0 for forbidden.
# Allowed: NA->NA, NA->START, START->START, START->HOLD, HOLD->HOLD, HOLD->NA
# Order: NA=0, START=1, HOLD=2
transition_matrix = np.zeros((POINTING_STATES, POINTING_STATES), dtype=float)
transition_matrix[0, 0] = 1  # NA->NA
transition_matrix[0, 1] = 1  # NA->START
transition_matrix[1, 1] = 1  # START->START
transition_matrix[1, 2] = 1  # START->HOLD
transition_matrix[2, 2] = 1  # HOLD->HOLD
transition_matrix[2, 0] = 1  # HOLD->NA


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


def estimate_supervised_hmm_params(sequences_X, sequences_y,
                                   state_count, transition_matrix, 
                                   covariance_type='diag',
                                   laplace=1.0, eps=1e-6):
    feature_count = sequences_X[0].shape[1]
    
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
    
    for X, y in zip(sequences_X, sequences_y):
        assert X.shape[0] == y.shape[0]
        start_counts[y[0]] += 1
        # transitions
        for t in range(len(y) - 1):
            i, j = y[t], y[t+1]
            transitions_count[i, j] += 1
        # emissions
        for k in range(state_count):
            mask = (y == k)
            if mask.any():
                Xk = X[mask]
                counts[k] += Xk.shape[0]
                sums[k]   += Xk.sum(axis=0)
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

def fill_nan(df, in_features, out_features, expected_sequence_length, log):
    features_in_dataset = [f for f in in_features if f in df]
    missing_features = list(set(in_features) - set(features_in_dataset))
    if len(missing_features) > 0:
        # input_frame = pad(input_frame, 1, missing_features)
        # print(f"Trial is missing features {log[1]}")
        # save_logs(log, "ERROR", f"Features are missing: {missing_features}")
        return None
    
    if df.shape[0] < expected_sequence_length:
        missing_rows = expected_sequence_length - df.shape[0]
        missing_rows = np.zeros((missing_rows, df.shape[1]), dtype=np.float64)
        missing_rows = pd.DataFrame(missing_rows, columns=df.columns)
        df = pd.concat(df, missing_rows, axis=0)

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
        print(f"Unable to fill missing data {log[1]}")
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


data_cache = OrderedDict()
input_features = 
output_features = ["POINTING_PHASE"]
training_data_dir = 
annotations_file = 
cache_limit = 12000
resample = 5 # 20Hz
window_size = 20
expected_sequence_length = 350
dataset = PointingDatasetBuilder(
    training_data_dir, 
    annotations_file, 
    data_cache,
    lambda df, trial_key: fill_nan(df, input_features, output_features),
    lambda df, trial_key: get_features(df, input_features, output_features, expected_sequence_length), 
    1, 
    window_size, 
    cache_limit,
    sample_rate=resample
)