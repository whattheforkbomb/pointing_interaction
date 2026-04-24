import sys
from os.path import isdir, realpath, dirname, basename, join
script_root = dirname(dirname(realpath(__file__)))
sys.path.insert(1, script_root)

# Custom
from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import load_input_features, load_output_features, pad_tailing, fill_nan

# data
import json
from collections import OrderedDict
import numpy as np
import pandas as pd

# util
from rich.progress import Progress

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

training_data_dirs = [
    "E:/PhD/interaction_study_data/NewPointingData/AUGMENTED",
    "E:/PhD/interaction_study_data/OldPointingData/AUGMENTED",
    "E:/PhD/interaction_study_data/NonPointingData/AUGMENTED",
]
# Load Trials - limited to right handed trials
trials = PointingDatasetBuilder.__fetchtrials__(
    training_data_dirs,
    restrictions = lambda _, trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT"
)
print(f"Total Trials Found: {len(trials)}")

print('\n###############################\n')
# Split data by participants, ensuring same ratio of participants from each dataset.
train_trials, validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
    trials, 0.3, 
    lambda a: a[PointingDatasetBuilder.DATASET_ID],
    lambda a: a[PointingDatasetBuilder.PARTICIPANT]
)
excluded_trial_groups = '\n'.join(excluded_trial_groups)
print(f"Training trials, after Participant Exclusion: {len(train_trials)}, Trials Exclusion Breakdown:\n{excluded_trial_groups}")

print('\n###############################\n')

train_trials = train_trials | validate_trials
input_feature_lists = load_input_features(["E:/PhD/interaction_study_data/fingerless_noCyclops-input"], False)
input_features = input_feature_lists[0]
output_feature_list = load_output_features("E:/PhD/interaction_study_data/phase_oneHanded-output.txt", classification=True)
output_features = [x[0] for x in output_feature_list]
# print(input_features, output_features)
expected_length = 450
resample = 1
window_size = 300
predicted = 200
nan_strategy = lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_length, log=None, phase_frame_indices=phase_frame_indices)
# exit()
# Build dataset from training trials
data_cache = OrderedDict()
train_dataset_builder = PointingDatasetBuilder(
    training_data_dirs,
    data_cache,
    nan_strategy,
    lambda df, trial_key: get_features(df, input_features, output_features, None, predicted, cadence=resample, log=None), 
    predicted, 
    window_size, 
    8000,
    allow_padded_trials=False,
    frame_restrictions=PointingDatasetBuilder.ANY_PHASE,
    sample_rate=resample,
    trials=train_trials
)
with Progress() as p_bar:
    train_dataset, train_dataset_breakdown, train_excluded_breakdown = train_dataset_builder.build(progress_bar=p_bar, log_file="")

full_len = len(train_dataset)
print(f"\nLoaded Dataset Trials: {full_len}")

dataset_truncation = 0.3
expected_trimmed_dataset_len = int(full_len * dataset_truncation)

nesting_extractor = lambda a: a[PointingDatasetBuilder.DATASET_ID]
lnocv_extractor = lambda a: a[PointingDatasetBuilder.PARTICIPANT]
behaviour_extractor = lambda a: a[PointingDatasetBuilder.BEHAVIOUR_INFO][1]

dataset_breakdown = {}
behaviour_df = []

# with Progress() as p_bar:
#     task = p_bar.add_task(f"Breaking down behaviours in training subset", total=full_len)
#     for idx in range(full_len):
#         f, l, s, annotations = train_dataset[idx]
#         d_id = nesting_extractor(annotations)
#         p_id = lnocv_extractor(annotations)
#         b_id = behaviour_extractor(annotations)

#         if d_id not in dataset_breakdown:
#             dataset_breakdown[d_id] = {}

#         if p_id not in dataset_breakdown[d_id]:
#             dataset_breakdown[d_id][p_id] = {}

#         if b_id not in dataset_breakdown[d_id][p_id]:
#             dataset_breakdown[d_id][p_id][b_id] = 1
#         else:
#             dataset_breakdown[d_id][p_id][b_id] = 1 + dataset_breakdown[d_id][p_id][b_id]

#         behaviour_df.append([idx, d_id, p_id, b_id])
#         p_bar.update(task, advance=1)
    
# behaviour_df = pd.DataFrame(behaviour_df, columns = ['index', 'database_id', 'participant_id', 'behaviour'])

dataset_breakdown_ppstr = json.dumps(train_dataset_breakdown, indent=1)
print(f"\nDataset breakdown:\n{dataset_breakdown_ppstr}")
dataset_excluded_breakdown_ppstr = json.dumps(train_excluded_breakdown, indent=1)
print(f"\nExcluded breakdown:\n{dataset_excluded_breakdown_ppstr}")

print('\n###############################\n')

random_state_seed = 628318
prng = np.random.RandomState(random_state_seed)

# get LNOCV folds
cv_folds = train_dataset.nested_leavepout_split(
    3, 
    nesting_extractor,
    lnocv_extractor #,
    # (dataset_truncation, behaviour_extractor)
)
print("Trials for each fold:")
for idx, (train, test, fields) in enumerate(cv_folds):
    train_len = len(train)
    test_len = len(test)
    fold_len = train_len + test_len
    print(f"Fold {idx} has {train_len} ({(train_len/full_len)*100:.2f}%) training samples and {test_len} ({(test_len/full_len)*100:.2f}%) testing samples")
    print(f"Expect fold to sum to {expected_trimmed_dataset_len} ({(expected_trimmed_dataset_len/full_len)*100:.2f}%) - actually {fold_len} ({(fold_len/full_len)*100:.2f}%)\n")
    print(f"Validation derived from: {fields}")
    # training_behaviours = behaviour_df.loc[train, :].groupby(['behaviour']).size()
    # testing_behaviours = behaviour_df.loc[test, :].groupby(['behaviour']).size()
    # print(f"\nFold behaviour breakdown:\n")
    # print(f"Training\n{training_behaviours}")
    # print(f"Testing\n{testing_behaviours}")

    train_rand = None
    train_labels = {}
    with Progress() as p_bar:
        t_task = p_bar.add_task("Checking Ratio of training trial labels", total=len(train))

        for t in train:
            f, l, s, annotations = train_dataset[t]
            behaviour = annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1]
            if behaviour not in train_labels:
                train_labels[behaviour] = {}
            
            # if train_rand is None and behaviour in ["HIPFIRE", "OUTSTRETCHED", "PROXIMAL"]:
            #     print("Random train pointing sample")
            #     print(l.shape, annotations)
            #     print(l)
            
            for l_idx in range(l.shape[0]):
                label = int(l[l_idx][0])
                if label not in train_labels[behaviour]:
                    train_labels[behaviour][label] = 0
                train_labels[behaviour][label] = train_labels[behaviour][label] + 1
            p_bar.advance(t_task)
    print(f"Training Output Label breakdown: {train_labels}")
    train_rand = prng.randint(0, len(train))
    f, l, s, annotations = train_dataset[train_rand]
    print("Random train sample")
    print(l.shape, annotations)
    print(l)


    test_labels = {}
    with Progress() as p_bar:
        t_task = p_bar.add_task("Checking Ratio of validation trial labels", total=len(train))

        for t in test:
            f, l, s, annotations = train_dataset[t]
            behaviour = annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1]
            if behaviour not in test_labels:
                test_labels[behaviour] = {}

            for l_idx in range(l.shape[0]):
                label = int(l[l_idx][0])
                if label not in test_labels[behaviour]:
                    test_labels[behaviour][label] = 0
                test_labels[behaviour][label] = test_labels[behaviour][label] + 1
            p_bar.advance(t_task)
    print(f"Validation Output Label breakdown: {test_labels}")

    print('\n###############################\n')
