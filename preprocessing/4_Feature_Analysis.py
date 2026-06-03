## Imports
# Input
from argparse import ArgumentParser
from pathlib import Path
import random
from os.path import isfile, isdir, join, dirname
from os import listdir, mkdir
from typing import Any, Callable

# Data
import numpy as np
import pandas as pd
import json

# Util
from itertools import groupby

# Plotting
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as ticker

# Logging
from rich.console import Console
from rich.progress import Progress


## Ensure run in common root dir for where data is located where data is stored

## Consts
AUGMENTED_TRIAL_DIR = "AUGMENTED"
DATA_DIRS = [
    f"OldPointingData/{AUGMENTED_TRIAL_DIR}",
    f"NewPointingData/{AUGMENTED_TRIAL_DIR}",
    f"NonPointingData/{AUGMENTED_TRIAL_DIR}"
]
RANDOM_SEED = 31415697

ANNOTATIONS_FILE = "Annotations.json"
NULL = "NULL"
AXIS_LABELS = ["X", "Y", "Z"]

FIRST_GESTURE_FRAME = "First Gesture Frame"
FIRST_HOLD_FRAME = "First Hold Frame"
LAST_HOLD_FRAME = "Last Hold Frame"
LAST_GESTURE_FRAME = "Last Gesture Frame"
DATASET_ID = "DATASET_ID"

console = Console()

#   We want to plot overall (with different lines (mean +/- S.D.) for different conditions, e.g. pointing vs non-pointing, different pointing behaviours)
#   We then want to breakdown to within a condition to show variability within, then the same for distracted vs focused, then same for a single behaviour and or participant
#   These may help to highlight why defining simple heuristics alone may not be feasible


# Initially Copilot Generated
class OnlineStats:
    """
    Welford's online algorithm for mean and variance of fixed-length vectors.
    Maintains stats per group key.
    """
    def __init__(self, n_points: int, trial_count: int):
        self.n_points = n_points
        self.trial_count = trial_count
        self.counts: dict[str, np.ndarray|float] = {}
        self.means: dict[str, np.ndarray|float] = {}
        self.M2s: dict[str, np.ndarray|float] = {}
        self.histograms: dict[str, np.ndarray] = {}
        self.max_length = 0
        self.target_yaw = {}
        self.target_pitch = {}

    def update_batch(self, feature_keys: list[str], trimmed_df: pd.DataFrame, temporal_features: dict[str, int], trial_length: int, trial_idx: int, hold_phase: np.ndarray):
        length = trimmed_df.shape[0]

        for key in feature_keys:
            if key in trimmed_df:
                if "OPTIMAL" in key or "FRC" in key:
                    hold_df = trimmed_df.loc[hold_phase,[key]].values.reshape(-1)
                    k = key.split(" ")[0]
                    if "YAW" in key:
                        self.target_yaw[k] = hold_df if k not in self.target_yaw else np.concat((hold_df, self.target_yaw[k]), axis=0)
                    elif "PITCH" in key:
                        self.target_pitch[k] = hold_df if k not in self.target_pitch else np.concat((hold_df, self.target_pitch[k]), axis=0)

                    if not np.all(np.isnan(hold_df)):
                        self.update_frame_feature(key, hold_df, hold_df.shape[0])
                else:
                    self.update_frame_feature(key, trimmed_df.loc[:,[key]].values.reshape(-1), length)

        for temporal_key, temporal_val in temporal_features.items():
            self.update_trial_feature(temporal_key, temporal_val, 1 if "DURATION" in temporal_key else trial_length, trial_idx)


    # For features evaluated across the whole trial (e.g. durations, phase counts)
    def update_trial_feature(self, key: str, stat: int, length: int, trial_idx: int):
        if key not in self.counts:
            self.counts[key] = 0.
            self.means[key] = 0.
            self.M2s[key] = 0.
            self.histograms[key] = np.zeros(self.trial_count) + np.nan
        # print(vec.shape, length, self.means[key].shape, self.means[key][:length].shape)
        self.histograms[key][trial_idx] = stat

        self.counts[key] += length
        cnt = self.counts[key]
        delta = stat - self.means[key]
        self.means[key] += delta / cnt
        self.M2s[key] += delta * (stat - self.means[key])

    # For features evaluated for each frame of the gesture
    def update_frame_feature(self, key: str, vec: np.ndarray, length: int):
        assert vec.shape[0] <= self.n_points, "Vector length mismatch."
        if key not in self.counts:
            self.counts[key] = np.zeros(self.n_points, dtype=np.float64)
            self.means[key] = np.zeros(self.n_points, dtype=np.float64) + np.nan
            self.M2s[key] = np.zeros(self.n_points, dtype=np.float64)
        # print(vec.shape, length, self.means[key].shape, self.means[key][:length].shape)

        nan_vals = np.isnan(vec)
        self.counts[key][:length][~nan_vals] += 1
        cnt = self.counts[key]
        self.means[key][:length][np.isnan(self.means[key][:length])] = 0
        delta = vec[~nan_vals] - self.means[key][:length][~nan_vals]
        self.means[key][:length][~nan_vals] += delta / cnt[:length][~nan_vals]
        self.M2s[key][:length][~nan_vals] += delta * (vec[~nan_vals] - self.means[key][:length][~nan_vals])

    def finalise(self, trim_gesture_length: int, trim_hold_length: int) -> pd.DataFrame:
        """
        Returns a tidy DataFrame with columns: group, t (0..100), mean, std
        """
        # t = np.linspace(0, 100, num=self.n_points)
        gesture_frame_rows = {
            'index': np.arange(-10, trim_gesture_length + 10)
        }
        hold_frame_rows = {
            'index': np.arange(-10, trim_hold_length + 10)
        }
        stats = {}
        histograms = {}
        bin_count = 20

        def get_histogram(key):
            h = self.histograms[key][~np.isnan(self.histograms[key])]
            start = np.min(h)
            end = np.max(h)
            hist_bins = np.linspace(start, end, bin_count+1)
            hist, _ = np.histogram(h, bins=hist_bins, range=(start, end))
            hist_data_kwargs = {
                "weights": [hist], 
                "label": key,
                "bins": hist_bins
            }
            histograms[key] = hist_data_kwargs

        def finalise_frame_stats(key, trim_length, frame_rows):
            count = self.counts[key][:trim_length] - 1
            count[(count[:] < 1)] = np.nan
            # truncate to the max observed gesture length
            mean = np.zeros(trim_length+20) + np.nan
            mean[10:-10] = self.means[key][:trim_length]
            std = np.zeros(trim_length+20) + np.nan
            std[10:-10] = np.sqrt(self.M2s[key][:trim_length] / count) # if cnt > 1 else np.zeros_like(mean)
            
            frame_rows[f"{key}_mean"] = mean
            frame_rows[f"{key}_stddev"] = std

        def finalise_trial_stats(key):
            count = self.counts[key] - 1
            # truncate to the max observed gesture length
            mean = self.means[key]
            std = np.sqrt(self.M2s[key] / count)
            
            stats[key] = {
                "mean": mean,
                "standard deviation": std,
                "count": np.sum(self.histograms[key][~np.isnan(self.histograms[key])])
            }

        for key in self.counts:
            hold_frames = "OPTIMAL" in key or "FRC" in key
            if "FRAMES" in key:
                finalise_trial_stats(key)
            elif "DURATION" in key:
                finalise_trial_stats(key)
                get_histogram(key)
            elif hold_frames:
                finalise_frame_stats(key, trim_hold_length, hold_frame_rows)
            else:
                finalise_frame_stats(key, trim_gesture_length, gesture_frame_rows)

        target_angles = {}
        # print(self.target_yaw.keys(), self.target_pitch.keys())
        for k in self.target_yaw.keys():
            target_angles[k] = np.column_stack((self.target_yaw[k], self.target_pitch[k]))
        # print(target_angles.keys())
        
        return pd.DataFrame(gesture_frame_rows), pd.DataFrame(hold_frame_rows), pd.DataFrame(stats), histograms, target_angles

def fetch_trials(data_dirs: list[str], limit: int = -1, restrictions: Callable[[str, dict[str, Any]], bool] | None = None) -> None|dict[str, tuple[str, dict[str,Any]]]:
    trials = {}
    for data_dir in data_dirs:
        dataset_id = Path(dirname(data_dir)).stem
        if not isdir(data_dir):
            print(f"Unable to locate data directory: {data_dir}")
            continue
        
        annotations_file = join(dirname(data_dir), ANNOTATIONS_FILE)
        if not isfile(annotations_file):
            print(f"Unable to locate data annotations: {annotations_file}")
            continue

        data_annotations = None
        with open(annotations_file, 'r') as data_annotations_file:
            data_annotations = json.load(data_annotations_file)
        
        if data_annotations is None:
            continue
        trial_files = listdir(data_dir)
        if limit > 0:
            trial_files = trial_files[0:limit]
        
        for trial_key in trial_files:
            include_trial = restrictions is None or restrictions(trial_key, data_annotations[trial_key])
            if include_trial:
                trials[trial_key] = (join(data_dir, trial_key), data_annotations[trial_key] | {"CLUSTER": data_annotations[trial_key]["Target"][0:2], "PARTICIPANT": trial_key.split('_')[0], DATASET_ID: dataset_id, "LEVEL_OF_FOCUS": "FOCUSED" if "FOCUSED" in trial_key else ("DISTRACTED" if "DISTRACTED" in trial_key else "NA")})

    return trials if len(trials) > 0 else None


def build_group_key(metadata: dict[str,Any], grouping_cols: list[str]) -> str:
    if not grouping_cols:
        return "ALL"
    parts = []
    for c in grouping_cols:
        val = metadata.get(c, None)
        parts.append(f"{c}={val}")
    return " | ".join(parts)

def plot_target_angles(optimal_angles, gk, plot_dir):
    mark = np.array([
        [0,1,1,1,0],
        [1,3,5,3,1],
        [1,5,10,5,1],
        [1,3,5,3,1],
        [0,1,1,1,0]
    ])

    n_col = len(optimal_angles.keys())
    if n_col < 1:
        return

    # TODO - Polar coord plot?
    fig, axes = plt.subplots(nrows=n_col, figsize=(10,24))
    print(gk)
    for i, k in enumerate(optimal_angles.keys()):
        a = optimal_angles[k]
        mn = np.nanmin(a, axis=0)
        means = np.nanmean(a, axis=0)
        precision = 2
        deviations = np.nanstd(a, axis=0)
        yaw_min = (int(np.floor(mn[0]))-10)*precision
        pitch_min = (int(np.floor(mn[1]))-10)*precision
        mx = np.nanmax(a, axis=0)
        yaw_max = (int(np.ceil(mx[0]))+10)*precision
        pitch_max = (int(np.ceil(mx[1]))+10)*precision
        # print(means, deviations, mn, mx)
        # build heatmap
        heatmap = np.zeros(((pitch_max-pitch_min),(yaw_max-yaw_min)))
        for sample in a[:]:
            if np.any(np.isnan(sample)): # should only occur for body ray cast vectors
                continue
            # print(sample)
            p = int(np.rint(sample[1]*precision)-pitch_min)
            y = int(np.rint(sample[0]*precision)-yaw_min)
            heatmap[p-2:p+3, y-2:y+3] += mark
        
        axes[i].imshow(heatmap, extent=[yaw_min//precision,yaw_max//precision,pitch_max//precision,pitch_min//precision])
        # axes[i].set_xlim(yaw_min, yaw_max)
        axes[i].xaxis.set_ticks(np.arange(yaw_min//precision, yaw_max//precision, ((yaw_max//precision)-(yaw_min//precision))//10))
        axes[i].set_xlabel("Yaw")
        print(f"{k} - Averages")
        print(f"Yaw: {means[0]:.2f} ({deviations[0]:.2f})")
        print(f"Pitch: {means[1]:.2f} ({deviations[1]:.2f})")
        # axes[i].set_ylim(pitch_min, pitch_max)
        axes[i].yaxis.set_ticks(np.arange(pitch_min//precision, pitch_max//precision, ((pitch_max//precision)-(pitch_min//precision))//10))
        axes[i].set_ylabel("Pitch")
        axes[i].set_title(f"{k} Angles")

        axes[i].set_box_aspect(heatmap.shape[0]/heatmap.shape[1])
    fig.suptitle(f"{gk} Optimal Pointing Vector Angles")

    fig_name = f"{gk}_optimal_vector_distribution.png"
    fig.savefig(join(plot_dir, fig_name))
    plt.close()

def main(root_dir: Path, plot_dir: Path):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    data_dirs = [join(root_dir, d) for d in DATA_DIRS]
    # Fetch Trials and Annotations
    # We limit to right handed trials, as this will include mirrored left handed trials.
    limit = -1
    trials = fetch_trials(data_dirs, restrictions = lambda _, trial_annotations: trial_annotations["Gesture Hand"] == "RIGHT", limit=limit)
    if not trials:
        raise RuntimeError("No CSV files found in data directories.")

    # Random sample ~10% for plotting
    k = {
        key: int(limit * 0.1) if (limit > 0) else max(1, int(len(listdir(join(root_dir, key))) * 0.1))
        for key in DATA_DIRS
    }
    # print(k)
    plot_files = [
        trial for key in DATA_DIRS for trial in random.sample([trial_key for trial_key, (_, ann) in trials.items() if f'{ann[DATASET_ID]}/AUGMENTED' == key], k[key])
    ]

    # Online stats per group
    # presume the max possible gesture length is 450 frames
    # Will want one of these for each 'group' we want to process
    frame_count = 450
    trial_count = len(trials)
    overall_stats = OnlineStats(frame_count, trial_count)
    pointing_stats = OnlineStats(frame_count, trial_count)
    non_pointing_stats = OnlineStats(frame_count, trial_count)
    hipfire_stats = OnlineStats(frame_count, trial_count)
    outstretched_stats = OnlineStats(frame_count, trial_count)
    proximal_stats = OnlineStats(frame_count, trial_count)
    distracted_stats = OnlineStats(frame_count, trial_count)
    focused_stats = OnlineStats(frame_count, trial_count)
    target_stats = {}
    # participant_stats = OnlineStats(450) # show plots for a single participant
    # target_stats = OnlineStats(450) # show plots for a single target

    # Collect plotting samples (only for the sampled files)
    plot_rows = []

    feature_gesture_cols = [
        "RIGHT_ELBOW_FLEXION VECTOR_COSINE", "RIGHT_SHOULDER_FLEXION VECTOR_COSINE", "RIGHT_FOREARM_HEAD_ALIGNMENT VECTOR_COSINE",
        "RIGHT_FOREARM_HEAD_ALIGNMENT PITCH", "RIGHT_FOREARM_HEAD_ALIGNMENT YAW", "RIGHT_SHOULDER_TO_RIGHT_HAND DISTANCE",
        "HEAD_RIGHT_HAND DISTANCE", "RIGHT_INDEX_TIP_VELOCITY_MAGNITUDE", "RIGHT_HAND_VELOCITY_MAGNITUDE", "RIGHT_HAND_RIGHT_SHOULDER_FRONTAL DISTANCE",
        "RIGHT_HAND_TORSO_SAGITTAL DISTANCE", "RIGHT_HAND_TORSO_TRANSVERSE DISTANCE", "RIGHT_HAND_TORSO_FRONTAL DISTANCE",
        "HEAD YAW", "RIGHT_FINGER_FLEXION VECTOR_COSINE"
    ]
    hold_feature_cols = [
        "OPTIMAL_HEAD YAW", "OPTIMAL_HEAD PITCH", "OPTIMAL_TORSO YAW", "OPTIMAL_TORSO PITCH", "OPTIMAL_HAND YAW", "OPTIMAL_HAND PITCH", "OPTIMAL_FINGER YAW", "OPTIMAL_FINGER PITCH", "HFRC YAW", "HFRC PITCH", "IFRC YAW", "IFRC PITCH"
    ]
    temporal_cols = [
        "LEFT_IS_NULL_PHASE", "RIGHT_IS_NULL_PHASE", "RIGHT_IS_START_PHASE", "RIGHT_IS_POINTING_PHASE", "IS_NULL_PHASE", "IS_START_PHASE", "IS_POINTING_PHASE"
    ]

    max_gesture_length = 0
    max_hold_length = 0
    with Progress() as t_bar: 
        t_task = t_bar.add_task(f"Calculating feature breakdowns", total=len(trials))
        for trial_idx, (trial_key, (path, annotations)) in enumerate(trials.items()):
            
            if "Non" not in annotations[DATASET_ID]:
                feature_cols = feature_gesture_cols + hold_feature_cols
            else:
                feature_cols = feature_gesture_cols

            try:
                df = pd.read_csv(path, usecols=feature_cols+temporal_cols)
            except Exception as e:
                print(f"[ERROR] Failed to read {path}: {e}")
                t_bar.advance(t_task, 1)
                continue

            start_frame = annotations[FIRST_GESTURE_FRAME]
            last_frame = annotations[LAST_GESTURE_FRAME]
            trimmed_df = df.loc[start_frame:last_frame, :]
            trial_length = df.shape[0]
            if max_gesture_length < trimmed_df.shape[0]:
                max_gesture_length = trimmed_df.shape[0]

            gesture_duration_ms = (last_frame - start_frame) * 10
            trial_temporal_stats = {
                "LEFT NULL FRAMES": np.sum(df["LEFT_IS_NULL_PHASE"].values),
                "RIGHT NULL FRAMES": np.sum(df["RIGHT_IS_NULL_PHASE"].values),
                "RIGHT START FRAMES": np.sum(df["RIGHT_IS_START_PHASE"].values),
                "RIGHT HOLD FRAMES": np.sum(df["RIGHT_IS_POINTING_PHASE"].values),
                "NULL FRAMES": np.sum(df["IS_NULL_PHASE"].values),
                "START FRAMES": np.sum(df["IS_START_PHASE"].values),
                "HOLD FRAMES": np.sum(df["IS_POINTING_PHASE"].values),
                "GESTURE DURATION (ms)": gesture_duration_ms
            }
            hold_phase_index = (trimmed_df["IS_POINTING_PHASE"].values)>0


            if "Non" not in annotations[DATASET_ID]:
                if max_hold_length < trial_temporal_stats["HOLD FRAMES"]:
                    max_hold_length = trial_temporal_stats["HOLD FRAMES"]
                trial_temporal_stats["HOLD DURATION (ms)"] = (annotations[LAST_HOLD_FRAME] - annotations[FIRST_HOLD_FRAME]) * 10
                trial_temporal_stats["START DURATION (ms)"] = (annotations[FIRST_HOLD_FRAME] - start_frame) * 10

            # Update streaming stats
            overall_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)

            groups = {"Overall": "All Trials"}

            match annotations["Behaviour"][1]:
                case "HIPFIRE" | "HIP-FIRE":
                    hipfire_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    pointing_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    groups["Gesture Breakdown"] = "Hipfire"
                case "PROXIMAL":
                    proximal_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    pointing_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    groups["Gesture Breakdown"] = "Proximal"
                case "OUTSTRETCHED":
                    outstretched_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    pointing_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    groups["Gesture Breakdown"] = "Outstretched"
                case _:
                    non_pointing_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    groups["Gesture Breakdown"] = "Non-Pointing"

            match annotations["LEVEL_OF_FOCUS"]:
                case "FOCUSED":
                    focused_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    # pointing_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    groups["Level of Focus"] = "Focused"
                case "DISTRACTED":
                    distracted_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    # pointing_stats.update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
                    groups["Level of Focus"] = "Distracted"
                case _:
                    pass

            if "Target" in annotations and annotations["Target"] != "NA" and "-1" not in annotations["Target"]:
                t_id = annotations["Target"][:2]
                if t_id not in target_stats:
                    target_stats[t_id] = OnlineStats(frame_count, trial_count)
                target_stats[t_id].update_batch(feature_cols, trimmed_df, trial_temporal_stats, trial_length, trial_idx, hold_phase_index)
            
            t_bar.advance(t_task, 1)
            # Keep this whole trial only if sampled for plotting
            if trial_key in plot_files:
                plot_rows.append((trimmed_df, hold_phase_index if "Non" not in annotations[DATASET_ID] else None, groups))

    # Finalise means/std
    # print("OVERALL")
    overall_gesture_mean_std, overall_hold_mean_std, overall_stats, overall_histograms, overall_angles = overall_stats.finalise(max_gesture_length, max_hold_length)
    # print("POINTING")
    pointing_gesture_mean_std, pointing_hold_mean_std, pointing_stats, pointing_histograms, pointing_angles = pointing_stats.finalise(max_gesture_length, max_hold_length)
    # print("NON")
    non_pointing_gesture_mean_std, non_pointing_hold_mean_std, non_pointing_stats, non_pointing_histograms, __ = non_pointing_stats.finalise(max_gesture_length, max_hold_length)
    # print("HIP_FIRE")
    hipfire_gesture_mean_std, hipfire_hold_mean_std, hipfire_stats, hipfire_histograms, hipfire_angles = hipfire_stats.finalise(max_gesture_length, max_hold_length)
    # print("PROXIMAL")
    proximal_gesture_mean_std, proximal_hold_mean_std, proximal_stats, proximal_histograms, proximal_angles = proximal_stats.finalise(max_gesture_length, max_hold_length)
    # print("OUTSTRETCHED")
    outstretched_gesture_mean_std, outstretched_hold_mean_std, outstretched_stats, outstretched_histograms, outstretched_angles = outstretched_stats.finalise(max_gesture_length, max_hold_length)
    # print("FOCUSED")
    focused_gesture_mean_std, focused_hold_mean_std, focused_stats, focused_histograms, focused_angles = focused_stats.finalise(max_gesture_length, max_hold_length)
    # print("DISTRACTED")
    distracted_gesture_mean_std, distracted_hold_mean_std, distracted_stats, distracted_histograms, distracted_angles = distracted_stats.finalise(max_gesture_length, max_hold_length)

    # Assemble plotting data
    # plot_df = pd.concat(plot_rows, ignore_index=True) if plot_rows else pd.DataFrame(columns=["file", "group", "t", "y"])
    # print(overall_stats)

    for gk, stat_df, histograms in [
        ("Overall", overall_stats, overall_histograms),
        ("Pointing", pointing_stats, pointing_histograms), 
        ("Non-Pointing", non_pointing_stats, non_pointing_histograms),
        ("Outstretched", outstretched_stats, outstretched_histograms),
        ("Hipfire", hipfire_stats, hipfire_histograms),
        ("Proximal", proximal_stats, proximal_histograms),
        ("Focused", focused_stats, focused_histograms),
        ("Distracted", distracted_stats, distracted_histograms),
    ]:
        stat_df.to_csv(join(plot_dir, f"{gk}_stats.csv"))

        n_col = len(histograms.keys())
        if n_col < 1:
            continue
        fig, axes = plt.subplots(ncols=n_col, figsize=(6 * n_col, 4), squeeze=False)
        for i, (f, hist_kwargs) in enumerate(histograms.items()):
            axes[0, i].hist(hist_kwargs["bins"][:-1], hist_kwargs["bins"], histtype='bar', stacked=False, edgecolor='k', linewidth=0.2, weights=hist_kwargs['weights'], color="#415E85")
            axes[0, i].set_xlabel("(ms)")
            axes[0, i].set_ylabel(f)
            fig.suptitle(f"{gk} Gesture Duration Histograms")


        fig_name = f"{gk}_gesture_histograms.png"
        fig.savefig(join(plot_dir, fig_name))
        plt.close()

    target_colours = [
        ["#FA5E5E", "#A23F3F", "#5A1515"],
        ["#FAF75E", "#A28C3F", "#5A4015"],
        ["#5EFA66", "#3FA260", "#155A31"],
        ["#5EC9FA", "#3F70A2", "#15355A"],
        ["#755EFA", "#703FA2", "#3E155A"],
    ]
    processed_targets = {}
    for t in target_stats.keys():
        t_stats = target_stats[t]
        target_id = f"Target-R{t[0]}-C{t[1]}"
        t_gesture_mean_std, t_hold_mean_std, t_stats, t_histograms, t_angles = t_stats.finalise(max_gesture_length, max_hold_length)
        processed_targets[target_id] = (t_hold_mean_std, target_colours[int(t[1])][int(t[0])])
        t_stats.to_csv(join(plot_dir, f"{target_id}_stats.csv"))
        plot_target_angles(t_angles, target_id, plot_dir)


    for gk, optimal_angles in [
        ("Overall", overall_angles),
        ("Pointing", pointing_angles),
        ("Outstretched", outstretched_angles),
        ("Hipfire", hipfire_angles),
        ("Proximal", proximal_angles),
        ("Focused", focused_angles),
        ("Distracted", distracted_angles),
    ]:
        plot_target_angles(optimal_angles, gk, plot_dir)
        
    # Plot per group in subplots

    # How to group data to plot for comparison
    # (Name, {group_name: group_stats})
    for plot_name, feature_cols, overall_mean_std, pointing_mean_std, non_pointing_mean_std, outstretched_mean_std, hipfire_mean_std, proximal_mean_std, focused_mean_std, distracted_mean_std in [
        ("Gesture", feature_gesture_cols, overall_gesture_mean_std, pointing_gesture_mean_std, non_pointing_gesture_mean_std, outstretched_gesture_mean_std, hipfire_gesture_mean_std, proximal_gesture_mean_std, focused_gesture_mean_std, distracted_gesture_mean_std),
        ("Hold", hold_feature_cols, overall_hold_mean_std, pointing_hold_mean_std, non_pointing_hold_mean_std, outstretched_hold_mean_std, hipfire_hold_mean_std, proximal_hold_mean_std, focused_hold_mean_std, distracted_hold_mean_std)
    ]:
        groupings = [
            ( "Overall", { "All Trials": (overall_mean_std, "#4C78A8") } ),
            ( "Gesture Breakdown", { 
                "Pointing": (pointing_mean_std, "#4C78A8"),
                "Non-Pointing": (non_pointing_mean_std, "#A84C99")
            }),
            ( "Pointing Breakdown", {
                "Outstretched": (outstretched_mean_std, "#A3924D"),
                "Hipfire": (hipfire_mean_std, "#4CA869"),
                "Proximal": (proximal_mean_std, "#4CA8A8")
            }),
            ( "Level of Focus", {
                "Focused" : (focused_mean_std, "#A84C4C"),
                "Distracted" : (distracted_mean_std, "#2C3697")
            })
        ]
        if plot_name == "Hold":
            groupings.append(( "Target", {
               t: processed_targets[t] for t in processed_targets.keys()
            }))

        for feature in feature_cols:
            n_groups = max(1, len(groupings))
            ncols = n_groups
            if n_col < 1:
                continue
            # nrows = int(np.ceil(n_groups / ncols))

            for with_full_plots in [False]:
                fig, axes = plt.subplots(ncols=ncols, figsize=(6 * ncols, 4), squeeze=False, sharex=True, sharey=True)
                for i, (group_name, group_stats) in enumerate(groupings):
                    ax = axes[0, i]

                    failed_to_load = 0
                    for g, (stats, colour) in group_stats.items():

                        # Overlay sampled trials (light)

                        index = stats[f"index"]
                        mean_name = f"{feature}_mean"
                        mean = None
                        std_name = f"{feature}_stddev"
                        std = None
                        if mean_name in stats:
                            mean = stats[mean_name]
                        else:
                            print(f"Unable to locate mean for {feature} in {g} for {group_name}")
                        if std_name in stats:
                            std = stats[std_name]
                        else:
                            print(f"Unable to locate standard deviation for {feature} in {g} for {group_name}")
                        
                        if mean is None or std is None:
                            failed_to_load = failed_to_load + 1
                            ax.text(0.5, 0.5, "MISSING DATA...", color='r')
                            continue

                        if with_full_plots and plot_rows:
                            for trial, hold_phase_indices, annotation in plot_rows:
                                if group_name in annotation and g in annotation[group_name] and feature in trial:
                                    if hold_phase_indices is not None:
                                        data_frames = trial.loc[hold_phase_indices, feature].values.reshape(-1)
                                    else:
                                        data_frames = trial[feature].values.reshape(-1)
                                    
                                    if mean.shape[0] >= data_frames.shape[0]:
                                        leading_padding = np.zeros(10) + np.nan
                                        # data_frames = trimmed_df[feature].values.reshape(-1)
                                        # print(f"data found with {data_frames.shape} frames, with expected index with {index.shape[0]}, max trial length = {max_gesture_length}")
                                        tailing_padding = np.zeros(mean.shape[0]-10-data_frames.shape[0]) + np.nan
                                        padded_data = np.concatenate([leading_padding, data_frames, tailing_padding])
                                        ax.plot(index, padded_data, color="#A8A8A8", alpha=0.05, linewidth=1, zorder=1.) #, label=f'{g} - 10%')

                        # Mean ± SD ribbon
                        ax.plot(index, mean, color=colour, linewidth=2, label=f"{g} - Mean", zorder=3.)
                        ax.fill_between(index, mean - std, mean + std, color=colour, alpha=0.25, label=f"{g} - ±1 SD", zorder=2.)

                    # # Event marker at 0% only if you used event-aligned window normalization
                    # if USE_EVENT_WINDOW:
                    #     ax.axvline(x=100.0 * PRE_FRAMES / (PRE_FRAMES + POST_FRAMES), color="k", linestyle="--", alpha=0.5)

                    box = ax.get_position()
                    ax.set_position([box.x0, box.y0, box.width, box.height * 0.9])
                    
                    ax.set_title(f"{group_name}", loc="left") # (n={int(len(trials))})", loc="left")
                    
                    legend_rows = len(group_stats)-failed_to_load
                    raw_handles, raw_labels = ax.get_legend_handles_labels()
                    # print(raw_labels)
                    group_indices = [i for i in range(legend_rows*2)]
                    group_indices = groupby(group_indices, lambda x: raw_labels[x].split(" - ")[0])
                    
                    handles = [None for _ in range(legend_rows*2)]
                    labels = [None for _ in range(legend_rows*2)]
                    for row, (g, indices) in enumerate(group_indices):
                    #     i = list(indices)
                    #     print(g, i)
                        mean, sd = tuple(indices)
                        # sd = i[1]
                        handles[row] = raw_handles[mean]
                        labels[row] = raw_labels[mean]
                        handles[row+legend_rows] = raw_handles[sd]
                        labels[row+legend_rows] = "±1 SD"
                    # handles, labels = ax.get_legend_handles_labels()

                    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(0.4, 1.05), ncol=2)
                    ax.set_xlabel("Time (10ms increments)")

                    if i == 0:
                        ax.set_ylabel(feature)
                    if "MAGNITUDE" in feature:
                        ax.set_ylim(top=5.)
                    ax.grid(True, alpha=0.2)

                # Hide unused subplots
                # for j in range(i + 1, nrows * ncols):
                #     r, c = divmod(j, ncols)
                #     fig.delaxes(axes[r][c])

                # fig.tight_layout()
                figure_dir = join(plot_dir, plot_name)
                if not isdir(figure_dir):
                    mkdir(figure_dir)
                fig_name = f"{feature}_profile_with_raw_plots.png" if with_full_plots else f"{feature}_profile.png"
                fig.savefig(join(figure_dir, fig_name))
                plt.close()
        # (Optional) Save results
        # mean_std.to_csv("mean_std_by_group.csv", index=False)
        # plot_df.to_csv("sampled_trials_plot_data.csv", index=False)

if __name__ == "__main__":
    parser = ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("-d", "--root_dir",        type=Path, nargs="?",   help="Path to directory containing training data.", default=None)
    parser.add_argument("-e", "--plot_dir",        type=Path, nargs="?",   help="Path to export figures.", default=None)
    args = parser.parse_args()
    if not args.root_dir:
        parser.exit(1, "Root directory not provided")
    if not args.plot_dir:
        parser.exit(1, "Plot export directory not provided")
    main(args.root_dir, args.plot_dir)
