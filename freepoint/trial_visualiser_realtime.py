# Boiler plate for file generated with copilot on GPT-4.1, Prompt:
# The provided file contains time series data of a person pointing to a target in 3d space. This data is useful for analysis, but not very human interpretable, as such a visualisation tool is required.
#
# Tool Requirements:
# - Load a given csv (which will look like the one attached).
# - Render the 3D mocap data (to show the user position and pose), with lines connecting the different landmarks, skipping landmarks that are missing.
# - In the same 3D space, show the target positions, using the corner coordinates to plot a plane for the target, and a point from the centre coordinates. The point of the ACTIVE_LED should be rendered in green.
# - The different rays (denoted by the RC suffix) should also be rendered, using the torso landmark as the origin.
# - The Sagittal, Transverse, and Frontal vectors should also be rendered (with the torso as the origin) with a length of 1000 units, in red, green, and blue respectively (these represent the coordinate system derived from points on the body).
# - Next to the 3d render, there should be a show the detected POINTING_PHASE, IS_POINTING, ARM_POSE, HAND, FINGER_INCORPORATION, and GESTURE_ORIENTATION.
# - Below this should be polar plots to show the current yaws and pitches of body angles (all the fields containing YAW, PITCH, or COSINE, which do do not contain SAGITTAL, TRANSVERSE, or FRONTAL)
# This should be followed by a bar plot for the distances between joints.
# Such a tool should work to accept just the next frame of data, such that either a pre-recorded csv (such as the one attached) can be provided and looped through, or one could stream data from another source (yet to be implemented).
# Have previously used pyplot for such a tool, but this is ultimately very slow to update each frame. plotly was also investigated, but doesn't truly support real-time processing.
# Please develop such a tool, utilising whichever package would be best suited to facilitating a real-time render of the data, providing justifications in the chat.

# Imports
## Profiling
import psutil

## Files
from argparse import ArgumentParser
from pathlib import Path
import sys
from os import listdir, getpid
from os.path import isfile, isdir, join
import collections

## Data
import numpy as np
import pandas as pd
from itertools import groupby

### Validation
from typing import Final
import re

## Render
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg
import pyqtgraph.opengl as gl

## Logging
from rich.table import Table
from rich.console import Console
from rich.progress import Progress

# Static
## Real-Time Sources
KINECT: Final = "KINECT"
WEBCAM: Final = "WEBCAM"
HEADSET: Final = "HEADSET"
REAL_TIME_SOURCES = [
    KINECT,
    WEBCAM,
    HEADSET,
]
PARTICIPANT_REGEX: Final = re.compile(r'^.*[A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+')
CONDITIONS = [
    ("ACCURATE", "FOCUSED"),
    ("ACCURATE", "DISTRACTED"),
    ("CASUAL", "FOCUSED"),
    ("CASUAL", "DISTRACTED")
]
LANDMARK_NAMES = [
    "RIGHT_INDEX_TIP",
    "RIGHT_INDEX_BASE",
    "RIGHT_HAND",
    "RIGHT_ELBOW",
    "RIGHT_SHOULDER",
    "LEFT_INDEX_TIP",
    "LEFT_INDEX_BASE",
    "LEFT_HAND",
    "LEFT_ELBOW",
    "LEFT_SHOULDER",
    "HEAD",
    "CYCLOPS",
    None
    # "RIGHT_toes",
    # "RIGHT_foot",
    # "RIGHT_shank",
    # "RIGHT_thigh",
    # "LEFT_toes",
    # "LEFT_foot",
    # "LEFT_shank",
    # "LEFT_thigh",
    # "pelvis"
]
TARGET_NAMES = [
    "TARGET_00",
    "TARGET_01",
    "TARGET_02",
    "TARGET_10",
    "TARGET_11",
    "TARGET_12",
    "TARGET_20",
    "TARGET_21",
    "TARGET_22",
    "TARGET_30",
    "TARGET_31",
    "TARGET_32",
    "TARGET_40",
    "TARGET_41",
    "TARGET_42",
]
RAY_CONFIG = {              
#    Name              Origin                    Direction               Colour
    "HFRC":           ("HEAD",                  "RIGHT_INDEX_TIP",    (0, 0, 1, 1)),
    "EFRC":           ("CYCLOPS",               "RIGHT_INDEX_TIP",    (1, 0, 1, 1)),
    "IFRC":           ("RIGHT_INDEX_BASE",    "RIGHT_INDEX_TIP",    (1, 0, 0, 1)),
    "FRC":            ("RIGHT_ELBOW",         "RIGHT_HAND",         (1, 1, 0, 1)),
    "OPTIMAL_TORSO":  (None,                    "SUBTARGET",            (0, 1, 0, 1)),
    "OPTIMAL_HEAD":   ("HEAD",                  "SUBTARGET",            (0.5, 1, 0, 1)),
    "OPTIMAL_HAND":   ("RIGHT_HAND",          "SUBTARGET",            (0, 1, 0.5, 1)),
    "OPTIMAL_FINGER": ("RIGHT_INDEX_TIP",     "SUBTARGET",            (1, 0.5, 0, 1)),
}

## Profiling
def process_memory():
    process = psutil.Process(getpid())
    mem_info = process.memory_info()
    return mem_info.rss

def profile(func):
    def wrapper(*args, **kwargs):

        mem_before = (process_memory()/1024)/1024
        result = func(*args, **kwargs)
        mem_after = (process_memory()/1024)/1024
        print(f"{func.__name__} | consumed memory: {mem_after - mem_before:.3f}MB (before: {mem_before:.3f}MB, after: {mem_after:.3f}MB)")

        return result
    return wrapper

## Logging
console = Console()

## Arguments
parser = ArgumentParser(description="Visualise Body Tracking and Pointing Detection/Prediction data")
parser.add_argument("-s", "--source_dir", type=Path, nargs="?", help="Path to directory containing recordings.")
parser.add_argument("-g", "--grouping", type=Path, nargs="?", const='.', help="If data is grouped into dirs, rather than just files being present. Can provide relative path to nested subdirectories if required. Examples: If you have data structured as '$data/$participant/$aggregated_data', then provide '-g aggregated'). If you have data aggregated into directories for participant or condition, just provide '-g'")
parser.add_argument("-l", "--live", type=str, nargs="?", const=KINECT, choices=REAL_TIME_SOURCES, help=f"Data source to use for real-time data.")
parser.add_argument("--fps", type=int, nargs="?", default=15, help=f"FPS with which to run the visualiser. Must be >= 1")
parser.add_argument("-b", "--buffer_size", type=int, nargs="?", default=50, help=f"FPS with which to run the visualiser. Must be >= 1")

# --- Utility functions ---
def load_csv_data(csv_path):
    df = pd.read_csv(csv_path)
    return df

def get_landmark_positions(row, landmark_names):
    # Returns dict: {name: (x, y, z) or None if missing}
    positions = {}
    for name in landmark_names:
        if name is None:
            positions["TORSO"] = (0,0,0)
        try:
            x, y, z = row[f'{name} X'], row[f'{name} Y'], row[f'{name} Z']
            if np.isnan(x) or np.isnan(y) or np.isnan(z):
                positions[name] = None
            else:
                positions[name] = (x, y, z)
        except KeyError:
            positions[name] = None
    return positions

def get_target_plane(row, target_name):
    # Returns plane corners and centre
    # def rotate_about_point(c_x, c_y, c_z, origin, yaw_rad, pitch_rad, roll_rad):
    #     rot_arr = np.array([
    #         [ (np.cos(yaw_rad) * np.cos(pitch_rad)), (np.cos(yaw_rad) * np.sin(pitch_rad) * np.sin(roll_rad)) - (np.sin(yaw_rad) * np.cos(roll_rad)), (np.cos(yaw_rad) * np.sin(pitch_rad) * np.cos(roll_rad)) + (np.sin(yaw_rad) * np.sin(roll_rad)) ],
    #         [ (np.sin(yaw_rad) * np.cos(pitch_rad)), (np.sin(yaw_rad) * np.sin(pitch_rad) * np.sin(roll_rad)) + (np.cos(yaw_rad) * np.cos(roll_rad)), (np.sin(yaw_rad) * np.sin(pitch_rad) * np.cos(roll_rad)) - (np.cos(yaw_rad) * np.sin(roll_rad)) ],
    #         [ -np.sin(pitch_rad), np.cos(pitch_rad) * np.sin(roll_rad), np.cos(pitch_rad) * np.cos(roll_rad) ]
    #     ])
    #     rotated = np.dot(rot_arr, np.array([c_x, c_y, c_z]))
    #     corner = origin + rotated
    #     return np.copy(corner)
    
    # def get_corners(x, y, z, roll, pitch, yaw):
    #     length = 190
    #     origin = np.array([x, y, z])
        
    #     top_left = rotate_about_point(0, length/2, length/2, origin, yaw, pitch, roll)
    #     top_right = rotate_about_point(0, -length/2, length/2, origin, yaw, pitch, roll)
    #     bottom_left = rotate_about_point(0, length/2, -length/2, origin, yaw, pitch, roll)
    #     bottom_right = rotate_about_point(0, -length/2, -length/2, origin, yaw, pitch, roll)
    #     return [
    #         (top_left[0], top_left[1], top_left[2]),
    #         (top_right[0], top_right[1], top_right[2]),
    #         (bottom_right[0], bottom_right[1], bottom_right[2]),
    #         (bottom_left[0], bottom_left[1], bottom_left[2])
    #     ]
    try:
        corners = [
            (row[f'{target_name}_TOP_LEFT X'], row[f'{target_name}_TOP_LEFT Y'], row[f'{target_name}_TOP_LEFT Z']),
            (row[f'{target_name}_TOP_RIGHT X'], row[f'{target_name}_TOP_RIGHT Y'], row[f'{target_name}_TOP_RIGHT Z']),
            (row[f'{target_name}_BOTTOM_RIGHT X'], row[f'{target_name}_BOTTOM_RIGHT Y'], row[f'{target_name}_BOTTOM_RIGHT Z']),
            (row[f'{target_name}_BOTTOM_LEFT X'], row[f'{target_name}_BOTTOM_LEFT Y'], row[f'{target_name}_BOTTOM_LEFT Z'])
        ]
        centre = (row[f'{target_name}_CENTRE X'], row[f'{target_name}_CENTRE Y'], row[f'{target_name}_CENTRE Z'])
        # yaw_rad = np.deg2rad(row[f'{target_name}_CENTRE YAW'])
        # pitch_rad = np.deg2rad(row[f'{target_name}_CENTRE PITCH'])
        # roll_rad = np.deg2rad(row[f'{target_name}_CENTRE ROLL'])
        # manual_corners = get_corners(*centre, roll_rad, pitch_rad, yaw_rad)
        # x = np.cos(yaw_rad) * np.cos(pitch_rad)
        # y = np.sin(yaw_rad) * np.cos(pitch_rad)
        # z = -np.sin(pitch_rad)
        # vector = np.array([x, y, z])
        # vector = np.cross(np.array(corners[2])-np.array(corners[3]), np.array(corners[0]-np.array(corners[3])))
        # unit_vector = vector / np.linalg.norm(vector)
        return corners, centre #, unit_vector#, manual_corners
    except KeyError:
        return None, None, None#, None

def get_active_led(row):
    try:
        return (row['SUBTARGET X'], row['SUBTARGET Y'], row['SUBTARGET Z'])
    except KeyError:
        return None

def get_rays(row, landmark_positions):
    # Find all columns ending with _RC_X, _RC_Y, _RC_Z    
    # def get_unit_vector(point_0, point_1):
    #     # vec = np.dot(axes_rot_mat, np.array(point_1)) - np.dot(axes_rot_mat, np.array(point_0))
    #     vec = np.array(point_1) - np.array(point_0)
    #     vec = vec / np.linalg.norm(vec)
    #     return np.dot(axes_rot_mat, vec)
    
    rays = []
    for ray, (ray_origin, ray_direction, colour) in RAY_CONFIG.items():
        if f"{ray} X" in row:
            # print("ray exists")
            try:
                x, y, z = row[f'{ray} X'], row[f'{ray} Y'], row[f'{ray} Z']
                if not (np.isnan(x) or np.isnan(y) or np.isnan(z)):
                    # unrotated_vec = np.dot(axes_rot_mat.T, np.array([x, y, z]))
                    # print("ray has value")
                    if ray_origin in landmark_positions and ray_direction in landmark_positions:
                        # print("ray origin known, returning ray data")
                        origin = landmark_positions[ray_origin]
                        if origin is None:
                            origin = np.array([0,0,0])

                        dest = None#np.dot(axes_rot_mat.T, get_unit_vector(origin, landmark_positions[ray_direction]))
                        # print("Orthogonality check:", np.allclose(np.dot(axes_rot_mat, axes_rot_mat.T), np.eye(3)), np.dot(axes_rot_mat, axes_rot_mat.T), np.eye(3))
                        # print("Determinant:", np.linalg.det(axes_rot_mat), "Should be 1")
                        rays.append((ray, origin, dest, np.array([x,y,z]), colour))
            except KeyError:
                continue
    return rays

# def get_axes(row):
#     # Returns dict: {axis: vector}
#     axes = {}
#     for axis, color in zip(['SAGITTAL_AXIS', 'TRANSVERSE_AXIS', 'FRONTAL_AXIS'], ['r', 'g', 'b']):
#         try:
#             x, y, z = row[f'{axis} X'], row[f'{axis} Y'], row[f'{axis} Z']
#             if not (np.isnan(x) or np.isnan(y) or np.isnan(z)):
#                 axes[axis] = (x, y, z, color)
#         except KeyError:
#             continue

#     axes_rot = None
#     if "SAGITTAL_AXIS" in axes and "TRANSVERSE_AXIS" in axes and "FRONTAL_AXIS" in axes:
#         # Normalize the axes
#         sagittal = np.array([axes["SAGITTAL_AXIS"][0], axes["SAGITTAL_AXIS"][1], axes["SAGITTAL_AXIS"][2]])
#         transverse = np.array([axes["TRANSVERSE_AXIS"][0], axes["TRANSVERSE_AXIS"][1], axes["TRANSVERSE_AXIS"][2]])
#         frontal = np.array([axes["FRONTAL_AXIS"][0], axes["FRONTAL_AXIS"][1], axes["FRONTAL_AXIS"][2]])

#         sagittal /= np.linalg.norm(sagittal)
#         transverse /= np.linalg.norm(transverse)
#         frontal /= np.linalg.norm(frontal)

#         # Construct the rotation matrix
#         axes_rot = np.column_stack([sagittal, transverse, frontal])

#     return axes, axes_rot

def get_body_angles(row):
    # Returns dict: {name: value}
    return {k: row[k] for k in row.index if (('YAW' in k or 'PITCH' in k or 'COSINE' in k) and not any(axis in k for axis in ['SAGITTAL', 'TRANSVERSE', 'FRONTAL']))}

def get_joint_distances(row):
    # Returns dict: {name: value}
    return {k: row[k] for k in row.index if 'DIST' in k}

class RecordingDataProvider():

    def __init__(self, source_dir, recording_dir = None, trial_override_dir = None, group_by_pattern=None):
        self.source_dir = source_dir
        self.recording_sub_dir = recording_dir
        self.trial_override_dir = trial_override_dir
        self.group_by_pattern = group_by_pattern

    def get_sources(self):
        if not isdir(self.source_dir):
            console.log("[red]Unable to locate directory[/red]")
            return None
        
        data_loaded = False
        if self.group_by_pattern is None:
            trial_data = { 
                d: [] for d in listdir(self.source_dir) if isdir(join(self.source_dir, d)) and PARTICIPANT_REGEX.search(d)
            }
            for p in trial_data.keys():
                trial_dir = join(self.source_dir, p)
                if self.recording_sub_dir is not None:
                    sub_dir = join(trial_dir, self.recording_sub_dir)
                    if not isdir(sub_dir):
                        console.log(f"[red]Unable to locate trial data at {sub_dir} (Directory does not exist)[/red]")
                    else: 
                        trial_dir = sub_dir

                trial_data[p] = [f for f in listdir(trial_dir) if f.endswith(".csv")]
                if len(trial_data[p]) < 1:
                    console.log(f"[red]Unable to locate trial data at {trial_dir} (No csv files within directory)[/red]")
                else:
                    data_loaded = True
        else:
            # print(dict(grouped_trials))
            trial_data = {
                k: [t[t.index(self.group_by_pattern)+1:] for t in v] for k, v in 
                    groupby(listdir(self.source_dir), lambda fname: fname.split(self.group_by_pattern)[0])
            }
            data_loaded = len(trial_data)
        
        if not data_loaded:
            console.log(f"[red]Unable to load any trial data: {self.source_dir} {self.recording_sub_dir} {self.group_by_pattern}[/red]")
            return {}
        
        print(f"Found {data_loaded} trials")

        return trial_data

    def get_source_generator(self, source: tuple[str, str], repeat = True):
        data_path = self.source_dir
        if self.recording_sub_dir is not None:
            if self.recording_sub_dir != '.':
                data_path = join(data_path, self.recording_sub_dir)
            data_path = join(data_path, source[0], source[1])
        else: 
            data_path = join(data_path, f"{source[0]}{self.group_by_pattern}{source[1]}")
        if not isfile(data_path):
            return None
        
        source = pd.read_csv(data_path, index_col=0, low_memory=True)
        print("Data Loaded")
        idx = 0
        lastIdx = source.shape[0]
        while idx < lastIdx:
            yield source.loc[idx, :]
            idx += 1

            if (idx == lastIdx) and repeat:
                idx = 0
                print("Looping")
        print("End of Trial")


# --- Main Visualiser Class ---
class MocapVisualiser(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('3D Pointing Trial Visualiser')
        # self.df = load_csv_data(csv_path)
        self.frame_idx = 0
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.playing = False
        self.source_id = None
        self.buffer = None
        self.buffer_idx = 0
        self.buffer_size = 50
        self.init_ui()
        # self.update_frame()

    def init_ui(self):
        layout = QtWidgets.QHBoxLayout(self)
        # 3D view
        self.gl_widget = gl.GLViewWidget()
        self.gl_widget.setCameraPosition(distance=4, elevation=20, azimuth=200)
        layout.addWidget(self.gl_widget, 3)
        # Side panel
        vbox = QtWidgets.QVBoxLayout()
        # Info labels
        self.info_labels = {}
        self.ray_info = {}
        self.sources = {}
        self.source_widget = QtWidgets.QVBoxLayout()
        self.source_key = QtWidgets.QComboBox()
        self.source_widget.addWidget(self.source_key)
        self.source_key.currentTextChanged.connect(self.select_source_key)
        self.source_val = QtWidgets.QComboBox()
        self.source_val.currentTextChanged.connect(self.select_source_val)
        self.source_widget.addWidget(self.source_val)
        vbox.addLayout(self.source_widget)
        for key in ['POINTING_PHASE', 'IS_POINTING', 'ARM_POSE', 'HAND', 'FINGER_INCORPORATION', 'GESTURE_ORIENTATION']:
            lbl = QtWidgets.QLabel()
            vbox.addWidget(lbl)
            self.info_labels[key] = lbl
        
        ray_layout = QtWidgets.QHBoxLayout()
        left_ray_layout = QtWidgets.QVBoxLayout()
        other_ray_layout = QtWidgets.QVBoxLayout()
        right_ray_layout = QtWidgets.QVBoxLayout()
        left_ray_layout.addWidget(QtWidgets.QLabel("OnHand Side:"))
        other_ray_layout.addWidget(QtWidgets.QLabel("Other:"))
        right_ray_layout.addWidget(QtWidgets.QLabel("OffHand Side:"))
        for ray in RAY_CONFIG.keys():
            lbl = QtWidgets.QLabel()
            if "RIGHT" in ray:
                left_ray_layout.addWidget(lbl)
            elif "LEFT" in ray:
                right_ray_layout.addWidget(lbl)
            else:
                other_ray_layout.addWidget(lbl)
            self.ray_info[ray] = lbl
        ray_layout.addLayout(left_ray_layout)
        ray_layout.addLayout(other_ray_layout)
        ray_layout.addLayout(right_ray_layout)
        vbox.addLayout(ray_layout)
        # Polar plot
        self.polar_plot = pg.PlotWidget(polar=True)
        vbox.addWidget(self.polar_plot, 1)
        # Bar plot
        self.bar_plot = pg.PlotWidget()
        vbox.addWidget(self.bar_plot, 1)
        # Controls
        hbox = QtWidgets.QHBoxLayout()
        self.btn_prev = QtWidgets.QPushButton('Prev', self)
        self.btn_toggle_play = QtWidgets.QPushButton('Play', self)
        self.btn_toggle_play.setCheckable(True)
        self.btn_next = QtWidgets.QPushButton('Next', self)
        # self.btn_pause = QtWidgets.QPushButton('Pause')
        hbox.addWidget(self.btn_prev)
        hbox.addWidget(self.btn_toggle_play)
        hbox.addWidget(self.btn_next)
        vbox.addLayout(hbox)
        self.frame_slider = QtWidgets.QSlider(orientation=QtCore.Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_slider.setEnabled(False)
        self.frame_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.frame_slider.setTickInterval(5)
        self.frame_slider.sliderReleased.connect(self.set_frame)
        vbox.addWidget(self.frame_slider)
        layout.addLayout(vbox, 2)
        # Connect
        self.btn_prev.clicked.connect(self.prev_frame)
        self.btn_toggle_play.clicked.connect(self.stop_start)
        self.btn_next.clicked.connect(self.next_frame)

    def clear_3d(self):
        for item in self.gl_widget.items[:]:
            self.gl_widget.removeItem(item)
        for item in self.polar_plot.items()[:]:
            self.polar_plot.removeItem(item)
        for item in self.bar_plot.items()[:]:
            self.bar_plot.removeItem(item)

    def set_buffer_idx(self, idx = None):
        if self.buffer is None or len(self.buffer) < 1:
            console.log("[red]Buffer is empty[/red]")
            return
        
        if idx is None:
            self.buffer_idx = self.buffer_idx + 1
        elif idx >= len(self.buffer) and idx < 0:
            console.log(f"[red]Requested idx ({idx}) not within buffer size ({len(self.buffer)})[/red]")
            return
        else:
            self.buffer_idx = idx

    @profile
    def get_frame(self):
        if self.buffer is None:
            console.log("[red]Buffer does not exist[/red]")
            return None
        
        if self.buffer_idx >= self.buffer.maxlen or self.buffer_idx >= len(self.buffer) or len(self.buffer) < 1:
            if self.source is None:
                console.log("[red]Source is not selected[/red]")
                return None
            
            next_frame = next(self.source)
            if next_frame is None:
                console.log("[red]No data from current source[/red]")
                return None
            
            self.buffer.append(next_frame)
            self.buffer_idx = len(self.buffer)-1

        if self.frame_slider.maximum() < len(self.buffer)-1:
            self.frame_slider.setMaximum(len(self.buffer)-1)

        return self.buffer[self.buffer_idx]

    # TODO: There is a leak somewhere in here...
    @profile
    def update_frame(self):
        self.clear_3d()
        if self.source is None:
            if self.playing:
                self.stop_play()
            console.log("[red]Unable to get next frame as source is not set, or failed to be instantiated.[/red]")
            return
        row = self.get_frame()
        if row is None:
            console.log(f"[red]No data for current frame in buffer ({self.buffer_idx}), from datasource: {self.source_id}.[/red]")
            return
        if self.frame_slider.value() != self.buffer_idx:
            self.frame_slider.setValue(self.buffer_idx)

        # Landmarks
        positions = get_landmark_positions(row, LANDMARK_NAMES)
        # Draw skeleton
        for name, pos in positions.items():
            if pos is not None:
                sp = gl.GLScatterPlotItem(pos=np.array([pos]), color=(1,1,1,1), size=10)
                self.gl_widget.addItem(sp)
        # Optionally connect landmarks (user can define pairs)
        # Target
        for target in TARGET_NAMES:
            # corners, centre, unit_vector, manual_corners = get_target_plane(row, target)
            corners, centre = get_target_plane(row, target)
            if corners:
                pts = np.array(corners + [corners[0]])
                plt = gl.GLLinePlotItem(pos=pts, color=(1,1,0,1), width=2, antialias=True)
                self.gl_widget.addItem(plt)
            # if manual_corners:
            #     m_pts = np.array(manual_corners + [manual_corners[0]])
            #     m_plt = gl.GLLinePlotItem(pos=m_pts, color=(1,1,1,1), width=2, antialias=True)
            #     self.gl_widget.addItem(m_plt)
            if centre:
                sp = gl.GLScatterPlotItem(pos=np.array([centre]), color=(1,1,0,1), size=15)
                self.gl_widget.addItem(sp)
                # Validate the computed orientation of the target
                # if unit_vector is not None:
                #     target_v = gl.GLLinePlotItem(pos=np.array([centre, (centre[0]+unit_vector[0]*2, centre[1]+unit_vector[1]*2, centre[2]+unit_vector[2]*2)]), color=(1,1,0,1), width=3, antialias=True)
                #     self.gl_widget.addItem(target_v)

        # ACTIVE_LED
        led = get_active_led(row)
        if led:
            sp = gl.GLScatterPlotItem(pos=np.array([led]), color=(0,1,0,1), size=15)
            self.gl_widget.addItem(sp)

        torso = np.array([0,0,0])

        # Axes
        for (x, y, z) in [(1,0,0), (0,1,0), (0,0,1)]:
            axis_vec = np.array([torso, (torso[0]+x*0.2, torso[1]+y*0.2, torso[2]+z*0.2)])
            col = (x,y,z,1)
            plt = gl.GLLinePlotItem(pos=axis_vec, color=col, width=3, antialias=True)
            self.gl_widget.addItem(plt)

        # Rays
        rays = get_rays(row, positions | {"SUBTARGET": led})
        if rays:
            for name, source, dest, vec, colour in rays:
                if source is None:
                    source = [0,0,0]
                pts = np.array([source, (source[0]+vec[0]*2, source[1]+vec[1]*2, source[2]+vec[2]*2)])
                plt = gl.GLLinePlotItem(pos=pts, color=colour, width=2, antialias=True)
                # plt = gl.GLLinePlotItem(pos=pts, color=(colour[0], colour[1], colour[2], 0.3), width=2, antialias=True)
                self.gl_widget.addItem(plt)
                # m_pts = np.array([source, (source[0]+dest[0]*2000, source[1]+dest[1]*2000, source[2]+dest[2]*2000)])
                # m_plt = gl.GLLinePlotItem(pos=m_pts, color=colour, width=2, antialias=True)
                # self.gl_widget.addItem(m_plt)
                err = row.get(f"{name} ERROR_COSINE", np.nan)
                yaw = row.get(f"{name} ERROR_YAW", np.nan)
                pitch = row.get(f"{name} ERROR_PITCH", np.nan)
                ray_label = self.ray_info[name]
                if "RIGHT" in name or "LEFT" in name:
                    ray_label.setText(f"{name[name.index('_')+1:]}: {err:.3f} ({yaw:.3f}, {pitch:.3f})")
                else:
                    ray_label.setText(f"{name}: {err:.3f} ({yaw:.3f}, {pitch:.3f})")
        # Info labels
        for key, lbl in self.info_labels.items():
            val = row.get(key, '')
            lbl.setText(f"{key}: {val}")
        # Polar plot
        self.polar_plot.clear()
        angles = get_body_angles(row)
        if angles:
            theta = np.linspace(0, 2*np.pi, len(angles), endpoint=False)
            vals = np.array(list(angles.values()))
            self.polar_plot.plot(theta, vals, pen=None, symbol='o')
        # Bar plot
        self.bar_plot.clear()
        dists = get_joint_distances(row)
        if dists:
            x = np.arange(len(dists))
            y = np.array(list(dists.values()))
            bg = pg.BarGraphItem(x=x, height=y, width=0.6)
            self.bar_plot.addItem(bg)
            self.bar_plot.getAxis('bottom').setTicks([list(zip(x, dists.keys()))])

    def next_frame(self):
        self.set_buffer_idx()
        self.update_frame()

    def prev_frame(self):
        self.set_buffer_idx(self.buffer_idx-1)
        self.update_frame()

    def set_frame(self):
        self.set_buffer_idx(self.frame_slider.value())
        self.update_frame()

    def start_play(self):
        self.playing = True
        self.btn_toggle_play.setText("Pause")
        if not self.timer.isActive():
            self.timer.start(int(1000/self.fps))

    def stop_play(self):
        self.playing = False
        self.btn_toggle_play.setText("Play")
        if self.timer.isActive():
            self.timer.stop()

    def stop_start(self):
        if self.playing:
            self.stop_play()
        else:
            self.start_play()

    def select_source_key(self, key):
        self.source_val.clear()
        if key in self.sources:
            self.source_id = (key, None)
            self.source_val.addItems([""] + self.sources[key])
        else:
            console.log(f"[red]Unable to load sources for given key: {key}[/red]")

    def select_source_val(self, val):
        if len(val) < 1: # ignore when new key is selected.
            return
        self.set_generator((self.source_id[0], val))

    def set_generator(self, source):
        if self.data_generator is None:
            console.log(f"[red]Data source has not been provided.[/red]")
            return
        
        try:
            self.buffer = collections.deque(maxlen=self.buffer_size)
            self.buffer_idx = 0
            self.source_id = source
            self.frame_slider.setValue(0)
            self.frame_slider.setMaximum(0)
            self.source = self.data_generator.get_source_generator(self.source_id)
            self.update_frame()
        except Exception as e:
            console.log(f"[red]Unable to create generator from selected source: {source} - {e}[/red]")

    def set_source(self, source, fps, buffer_size):
        if self.playing:
            self.stop_play()
        self.fps = fps
        self.data_generator = source
        sources = self.data_generator.get_sources()
        if sources:
            self.sources = sources
            self.buffer_size = buffer_size
            # default_source = list(self.sources.keys())[0]
            # self.source_key = (default_source, self.sources[default_source][0])
            self.source_key.clear()
            self.source_key.addItems(self.sources.keys())
            self.source_key.setCurrentIndex(0)
            self.source_val.setCurrentIndex(0)
            self.frame_slider.setEnabled(True)
            # self.select_source_key(default_source)
            # # self.source = self.data_generator.get_source_generator(("2024-03-29_5148eabf-9910-415a-8d7b-d74965bb6bd9", "ACCURATE_FOCUSED_0_Target-01202.csv"))
            # self.source = self.data_generator.get_source_generator(self.source_key)
            # self.update_frame()
        else:
            console.print("[red]Unable to create generator for the data source[/red]")

if __name__ == '__main__':
    args = parser.parse_args()

    print("LAUNCHING")
    app = QtWidgets.QApplication([])

    generator = None
    if args.source_dir is not None:
        if args.grouping is not None:
            generator = RecordingDataProvider(args.source_dir, recording_dir=args.grouping)
        else:
            generator = RecordingDataProvider(args.source_dir, group_by_pattern="_")

    if args.live is not None:
        if generator is not None:
            console.log("[red]Both pre-recorded and live data sources have been provided, please only provide one.[/red]")
            parser.print_help()
            exit(1)
        
        # TODO
        if args.live in REAL_TIME_SOURCES:
            # generator = RealTimeDataProvider(args.live)
            pass

    if generator is None:
        console.log("[red]No data source is provided.[/red]")
        parser.print_help()
        exit(1)

    w = MocapVisualiser()
    w.set_source(generator, args.fps, args.buffer_size)

    w.show()
    sys.exit(app.exec_())
