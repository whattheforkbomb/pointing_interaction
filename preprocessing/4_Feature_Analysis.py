## Imports
# Input
from argparse import ArgumentParser
from pathlib import Path
import random
import traceback
from os.path import isfile, isdir, join, dirname
from os import listdir, environ, getcwd, makedirs
from typing import Any, Callable
import warnings

# Data
import numpy as np
import pandas as pd
import json

# Util
import datetime as dt
from itertools import groupby

# Plotting
import matplotlib.pyplot as plt

# Logging
from rich.table import Table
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

ANNOTATIONS_FILE = "annotations.json"
NULL = "NULL"
AXIS_LABELS = ["X", "Y", "Z"]

FIRST_GESTURE_FRAME = "First Gesture Frame"
FIRST_HOLD_FRAME = "First Hold Frame"
LAST_HOLD_FRAME = "Last Hold Frame"
LAST_GESTURE_FRAME = "Last Gesture Frame"

console = Console()

# TODO - Get stats and plots for features in dataset (joint angles, distances, velocity, abs of features)
#   We want to plot overall (with different lines (mean +/- S.D.) for different conditions, e.g. pointing vs non-pointing, different pointing behaviours)
#   We then want to breakdown to within a condition to show variability within, then the same for distracted vs focused, then same for a single behaviour and or participant
#   These may help to highlight why defining simple heuristics alone may not be feasible


# Initially Copilot Generated
class OnlineStats:
    """
    Welford's online algorithm for mean and variance of fixed-length vectors.
    Maintains stats per group key.
    """
    def __init__(self, n_points: int):
        self.n_points = n_points
        self.counts: dict[str, int] = {}
        self.means: dict[str, np.ndarray] = {}
        self.M2s: dict[str, np.ndarray] = {}
        self.max_length = 0

    def update_batch(self, keys: list[str], df: pd.DataFrame, annotation: dict[str, Any]):
        start_frame = annotation[FIRST_GESTURE_FRAME]
        last_frame = annotation[LAST_GESTURE_FRAME]
        length = last_frame - start_frame + 1
        if self.max_length < length:
            self.max_length = length

        for key in keys:
            if key in df:
                self.update(key, df.loc[start_frame:last_frame, [key]].values.reshape(-1))

    def update(self, key: str, vec: np.ndarray):
        assert vec.shape[0] <= self.n_points, "Vector length mismatch."
        length = vec.shape[0]
        if key not in self.counts:
            self.counts[key] = 0
            self.means[key] = np.zeros(self.n_points, dtype=np.float64)
            self.M2s[key] = np.zeros(self.n_points, dtype=np.float64)
        # print(vec.shape, length, self.means[key].shape, self.means[key][:length].shape)

        self.counts[key] += 1
        cnt = self.counts[key]
        delta = vec - self.means[key][:length]
        self.means[key][:length] += delta / cnt
        self.M2s[key][:length] += delta * (vec - self.means[key][:length])

    def finalize(self) -> pd.DataFrame:
        """
        Returns a tidy DataFrame with columns: group, t (0..100), mean, std
        """
        # t = np.linspace(0, 100, num=self.n_points)
        plot_index = np.arange(-10, self.max_length + 10)
        rows = {
            "index": plot_index
        }
        for key in self.counts:
            cnt = self.counts[key]
            # truncate to the max observed gesture length
            mean = np.zeros_like(plot_index) + np.nan
            mean[10:-10] = self.means[key][:self.max_length]
            std = np.zeros_like(plot_index) + np.nan
            std[10:-10] = np.sqrt(self.M2s[key][:self.max_length] / max(cnt - 1, 1)) if cnt > 1 else np.zeros_like(mean)
            
            rows[f"{key}_mean"] = mean
            rows[f"{key}_stddev"] = std
            # for tt, m, s in zip(plot_index, mean, std):
            #     rows.append({"group": key, "t": tt, "mean": m, "std": s, "n": cnt})
        return pd.DataFrame(rows)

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
                trials[trial_key] = (join(data_dir, trial_key), data_annotations[trial_key] | {"CLUSTER": data_annotations[trial_key]["Target"][0:2], "PARTICIPANT": trial_key.split('_')[0], "DATASET_ID": dataset_id, "LEVEL_OF_FOCUS": "FOCUSED" if "FOCUSED" in trial_key else ("DISTRACTED" if "DISTRACTED" in trial_key else "NA")})

    return trials if len(trials) > 0 else None


# TODO - update this to allow passing in an extractor
def build_group_key(metadata: dict[str,Any], grouping_cols: list[str]) -> str:
    if not grouping_cols:
        return "ALL"
    parts = []
    for c in grouping_cols:
        val = metadata.get(c, None)
        parts.append(f"{c}={val}")
    return " | ".join(parts)

def main(root_dir: Path|None):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    if not root_dir:
        raise RuntimeError("Root directory not provided")

    data_dirs = [join(root_dir, d) for d in DATA_DIRS]
    # Fetch Trials and Annotations
    # We limit to right handed trials, as this will include mirrored left handed trials.
    trials = fetch_trials(data_dirs, restrictions = lambda _, trial_annotations: trial_annotations["Gesture Hand"] == "RIGHT")
    if not trials:
        raise RuntimeError("No CSV files found in data directories.")

    # Random sample ~10% for plotting
    k = max(1, int(len(trials) * 0.1))
    # plot_files = {
    #     key: [random.sample([trial_key for trial_key, (_, ann) in trials.items() if ann["DATASET_ID"] == key], k)] for key in DATA_DIRS
    # }

    # Online stats per group
    # presume the max possible gesture length is 450 frames
    # Will want one of these for each 'group' we want to process
    overall_stats = OnlineStats(450)
    non_pointing_stats = OnlineStats(450)
    hipfire_stats = OnlineStats(450)
    outstretched_stats = OnlineStats(450)
    proximal_stats = OnlineStats(450)
    distracted_stats = OnlineStats(450)
    focused_stats = OnlineStats(450)
    # participant_stats = OnlineStats(450) # show plots for a single participant
    # target_stats = OnlineStats(450) # show plots for a single target

    # Collect plotting samples (only for the sampled files)
    plot_rows = []

    feature_cols = ["RIGHT_ELBOW_FLEXION VECTOR_COSINE", "RIGHT_SHOULDER_FLEXION VECTOR_COSINE", "RIGHT_FOREARM_HEAD_ALIGNMENT VECTOR_COSINE", "RIGHT_SHOULDER_TO_RIGHT_HAND DISTANCE", "HEAD_RIGHT_HAND DISTANCE", "RIGHT_INDEX_TIP_VELOCITY_MAGNITUDE", "RIGHT_HAND_VELOCITY_MAGNITUDE"]

    with Progress() as t_bar: 
        t_task = t_bar.add_task(f"Processing Transitions in Data", total=len(trials))
        for trial_key, (path, annotations) in trials.items():

            try:
                df = pd.read_csv(path)
            except Exception as e:
                print(f"[ERROR] Failed to read {path}: {e}")
                t_bar.advance(t_task, 1)
                continue

            # Update streaming stats
            overall_stats.update_batch(feature_cols, df, annotations)

            match annotations["Behaviour"][1]:
                case "HIPFIRE" | "HIP-FIRE":
                    hipfire_stats.update_batch(feature_cols, df, annotations)
                case "PROXIMAL":
                    proximal_stats.update_batch(feature_cols, df, annotations)
                case "OUTSTRETCHED":
                    outstretched_stats.update_batch(feature_cols, df, annotations)
                case _:
                    non_pointing_stats.update_batch(feature_cols, df, annotations)

            match annotations["LEVEL_OF_FOCUS"]:
                case "FOCUSED":
                    focused_stats.update_batch(feature_cols, df, annotations)
                case "Distracted":
                    distracted_stats.update_batch(feature_cols, df, annotations)
                case _:
                    pass
            t_bar.advance(t_task, 1)
            # Keep this whole trial only if sampled for plotting
            # if path in plot_files:
            #     plot_rows.append(pd.DataFrame({
            #         "file": [fname_base] * N_POINTS,
            #         "group": [group_key] * N_POINTS,
            #         "t": np.linspace(0, 100, num=N_POINTS),
            #         "y": norm_vec
            #     }))

    # Finalize means/std
    overall_mean_std = overall_stats.finalize()
    # non_pointing_mean_std = non_pointing_stats.finalize()
    hipfire_mean_std = hipfire_stats.finalize()
    proximal_mean_std = proximal_stats.finalize()
    outstretched_mean_std = outstretched_stats.finalize()
    focused_mean_std = focused_stats.finalize()
    distracted_mean_std = distracted_stats.finalize()

    # Assemble plotting data
    # plot_df = pd.concat(plot_rows, ignore_index=True) if plot_rows else pd.DataFrame(columns=["file", "group", "t", "y"])

    # Plot per group in subplots

    # How to group data to plot for comparison
    # (Name, {group_name: group_stats})
    groupings = [
        ( "Overall", { "All Trials": (overall_mean_std, "#4C78A8") } ),
        ( "Gesture Breakdown", {
            "Outstretched": (outstretched_mean_std, "#A3924D"),
            "Hipfire": (hipfire_mean_std, "#4CA869"),
            "Proximal": (proximal_mean_std, "#4CA8A8"),
            # "Non-Pointing": (non_pointing_mean_std, "#A84C99")
        }),
        ( "Level of Focus", {
            "Focused" : (focused_mean_std, "#A84C4C"),
            "Distracted" : (distracted_mean_std, "#2C3697")
        })
    ]

    for feature in feature_cols:
        n_groups = max(1, len(groupings))
        ncols = min(3, n_groups)
        # nrows = int(np.ceil(n_groups / ncols))
        fig, axes = plt.subplots(nrows=1, ncols=ncols, figsize=(6 * ncols, 4), squeeze=False, sharex=True, sharey=True)

        for i, (group_name, group_stats) in enumerate(groupings):
            ax = axes[i]

            for g, (stats, colour) in group_stats.items():

                # Overlay sampled trials (light)
                # if not plot_df.empty:
                #     p = plot_df[plot_df["group"] == g]
                #     # Draw all sampled trials for this group
                #     for _, trial in p.groupby("file"):
                #         ax.plot(trial["t"], trial["y"], color="0.7", alpha=0.25, linewidth=1)

                index = stats[f"index"]
                mean = stats[f"{feature}_mean"]
                std = stats[f"{feature}_stddev"]
                # Mean ± SD ribbon
                ax.fill_between(index, mean - std, mean + std, color=colour, alpha=0.25, label="±1 SD")
                ax.plot(index, mean, color=colour, linewidth=2, label=f"{g} - Mean")

            # # Event marker at 0% only if you used event-aligned window normalization
            # if USE_EVENT_WINDOW:
            #     ax.axvline(x=100.0 * PRE_FRAMES / (PRE_FRAMES + POST_FRAMES), color="k", linestyle="--", alpha=0.5)

            ax.set_title(f"{group_name} (n={int(len(trials))})", loc="left")
            ax.legend()
            ax.set_xlabel("Time (10ms increments)")
            ax.set_ylabel(feature)
            ax.grid(True, alpha=0.2)

        # Hide unused subplots
        # for j in range(i + 1, nrows * ncols):
        #     r, c = divmod(j, ncols)
        #     fig.delaxes(axes[r][c])

        fig.tight_layout()
        plt.show()
        # (Optional) Save results
        # mean_std.to_csv("mean_std_by_group.csv", index=False)
        # plot_df.to_csv("sampled_trials_plot_data.csv", index=False)

if __name__ == "__main__":
    parser = ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("-d", "--root_dir",        type=Path, nargs="?",   help="Path to directory containing training data.", default=None)
    args = parser.parse_args()
    main(args.root_dir)
