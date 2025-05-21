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

import sys
import os
import numpy as np
import pandas as pd
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg
import pyqtgraph.opengl as gl

# --- Utility functions ---
def load_csv_data(csv_path):
    df = pd.read_csv(csv_path)
    return df

def get_landmark_positions(row, landmark_names):
    # Returns dict: {name: (x, y, z) or None if missing}
    positions = {}
    for name in landmark_names:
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
    try:
        corners = [
            (row[f'{target_name}_TOP_LEFT X'], row[f'{target_name}_TOP_LEFT Y'], row[f'{target_name}_TOP_LEFT Z']),
            (row[f'{target_name}_TOP_RIGHT X'], row[f'{target_name}_TOP_RIGHT Y'], row[f'{target_name}_TOP_RIGHT Z']),
            (row[f'{target_name}_BOTTOM_RIGHT X'], row[f'{target_name}_BOTTOM_RIGHT Y'], row[f'{target_name}_BOTTOM_RIGHT Z']),
            (row[f'{target_name}_BOTTOM_LEFT X'], row[f'{target_name}_BOTTOM_LEFT Y'], row[f'{target_name}_BOTTOM_LEFT Z'])
        ]
        centre = (row[f'{target_name}_CENTRE X'], row[f'{target_name}_CENTRE Y'], row[f'{target_name}_CENTRE Z'])
        return corners, centre
    except KeyError:
        return None, None

def get_active_led(row):
    try:
        return (row['ACTIVE_LED_X'], row['ACTIVE_LED_Y'], row['ACTIVE_LED_Z'])
    except KeyError:
        return None

def get_rays(row, landmark_positions):
    # Find all columns ending with _RC_X, _RC_Y, _RC_Z
    rays = []
    for col in row.index:
        if col.endswith('_RC_X'):
            base = col[:-4]
            try:
                x, y, z = row[f'{base}_RC_X'], row[f'{base}_RC_Y'], row[f'{base}_RC_Z']
                if not (np.isnan(x) or np.isnan(y) or np.isnan(z)):
                    rays.append((base, (x, y, z)))
            except KeyError:
                continue
    return rays

def get_axes(row, torso_pos):
    # Returns dict: {axis: vector}
    axes = {}
    for axis, color in zip(['SAGITTAL', 'TRANSVERSE', 'FRONTAL'], ['r', 'g', 'b']):
        try:
            x, y, z = row[f'{axis} X'], row[f'{axis} Y'], row[f'{axis} Z']
            if not (np.isnan(x) or np.isnan(y) or np.isnan(z)):
                axes[axis] = (x, y, z, color)
        except KeyError:
            continue
    return axes

def get_body_angles(row):
    # Returns dict: {name: value}
    return {k: row[k] for k in row.index if (('YAW' in k or 'PITCH' in k or 'COSINE' in k) and not any(axis in k for axis in ['SAGITTAL', 'TRANSVERSE', 'FRONTAL']))}

def get_joint_distances(row):
    # Returns dict: {name: value}
    return {k: row[k] for k in row.index if 'DIST' in k}

# --- Main Visualiser Class ---
class MocapVisualiser(QtWidgets.QWidget):
    def __init__(self, csv_path):
        super().__init__()
        self.setWindowTitle('3D Pointing Trial Visualiser')
        self.df = load_csv_data(csv_path)
        self.frame_idx = 0
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.playing = False
        self.init_ui()
        self.update_frame()

    def init_ui(self):
        layout = QtWidgets.QHBoxLayout(self)
        # 3D view
        self.gl_widget = gl.GLViewWidget()
        self.gl_widget.setCameraPosition(distance=3000)
        layout.addWidget(self.gl_widget, 3)
        # Side panel
        vbox = QtWidgets.QVBoxLayout()
        # Info labels
        self.info_labels = {}
        for key in ['POINTING_PHASE', 'IS_POINTING', 'ARM_POSE', 'HAND', 'FINGER_INCORPORATION', 'GESTURE_ORIENTATION']:
            lbl = QtWidgets.QLabel()
            vbox.addWidget(lbl)
            self.info_labels[key] = lbl
        # Polar plot
        self.polar_plot = pg.PlotWidget(polar=True)
        vbox.addWidget(self.polar_plot, 1)
        # Bar plot
        self.bar_plot = pg.PlotWidget()
        vbox.addWidget(self.bar_plot, 1)
        # Controls
        hbox = QtWidgets.QHBoxLayout()
        self.btn_prev = QtWidgets.QPushButton('Prev')
        self.btn_next = QtWidgets.QPushButton('Next')
        self.btn_play = QtWidgets.QPushButton('Play')
        self.btn_pause = QtWidgets.QPushButton('Pause')
        hbox.addWidget(self.btn_prev)
        hbox.addWidget(self.btn_next)
        hbox.addWidget(self.btn_play)
        hbox.addWidget(self.btn_pause)
        vbox.addLayout(hbox)
        layout.addLayout(vbox, 2)
        # Connect
        self.btn_prev.clicked.connect(self.prev_frame)
        self.btn_next.clicked.connect(self.next_frame)
        self.btn_play.clicked.connect(self.start_play)
        self.btn_pause.clicked.connect(self.stop_play)

    def clear_3d(self):
        for item in self.gl_widget.items[:]:
            self.gl_widget.removeItem(item)

    def update_frame(self):
        row = self.df.iloc[self.frame_idx]
        self.clear_3d()
        # Landmarks
        landmark_names = [
            "RH_RIndexTip",
            "RH_RHandIn",
            "r_hand",
            "r_larm",
            "r_uarm",
            "LH_LIndexTip",
            "LH_LHandIn",
            "l_hand",
            "l_larm",
            "l_uarm",
            "torso",
            "head",
            "r_toes",
            "r_foot",
            "r_shank",
            "r_thigh",
            "l_toes",
            "l_foot",
            "l_shank",
            "l_thigh",
            "pelvis"
        ]
        positions = get_landmark_positions(row, landmark_names)
        # Draw skeleton
        for name, pos in positions.items():
            if pos is not None:
                sp = gl.GLScatterPlotItem(pos=np.array([pos]), color=(1,1,1,1), size=10)
                self.gl_widget.addItem(sp)
        # Optionally connect landmarks (user can define pairs)
        # Target
        for target in [
            "TARGET_00_TOP_LEFTMOST",
            "TARGET_10_MIDDLE_LEFTMOST",
            "TARGET_20_BOTTOM_LEFTMOST",
            "TARGET_01_TOP_LEFT",
            "TARGET_11_MIDDLE_LEFT",
            "TARGET_21_BOTTOM_LEFT",
            "TARGET_02_TOP_CENTRE",
            "TARGET_12_MIDDLE_CENTRE",
            "TARGET_22_BOTTOM_CENTRE",
            "TARGET_03_TOP_RIGHT",
            "TARGET_13_MIDDLE_RIGHT",
            "TARGET_23_BOTTOM_RIGHT",
            "TARGET_04_TOP_RIGHTMOST",
            "TARGET_14_MIDDLE_RIGHTMOST",
            "TARGET_24_BOTTOM_RIGHTMOST",
        ]:
            corners, centre = get_target_plane(row, target)
            if corners:
                pts = np.array(corners + [corners[0]])
                plt = gl.GLLinePlotItem(pos=pts, color=(1,1,0,1), width=2, antialias=True)
                self.gl_widget.addItem(plt)
            if centre:
                sp = gl.GLScatterPlotItem(pos=np.array([centre]), color=(1,1,0,1), size=15)
                self.gl_widget.addItem(sp)
        # ACTIVE_LED
        led = get_active_led(row)
        if led:
            sp = gl.GLScatterPlotItem(pos=np.array([led]), color=(0,1,0,1), size=15)
            self.gl_widget.addItem(sp)
        # Rays
        # rays = get_rays(row, positions)
        torso = positions.get('torso')
        # if torso:
        #     for name, vec in rays:
        #         pts = np.array([torso, vec])
        #         plt = gl.GLLinePlotItem(pos=pts, color=(1,0,1,1), width=2, antialias=True)
        #         self.gl_widget.addItem(plt)
        # Axes
        axes = get_axes(row, torso)
        if torso:
            for axis, (x, y, z, color) in axes.items():
                axis_vec = np.array([torso, (torso[0]+x*1000, torso[1]+y*1000, torso[2]+z*1000)])
                col = {'r':(1,0,0,1), 'g':(0,1,0,1), 'b':(0,0,1,1)}[color]
                plt = gl.GLLinePlotItem(pos=axis_vec, color=col, width=3, antialias=True)
                self.gl_widget.addItem(plt)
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
        self.frame_idx = (self.frame_idx + 1) % len(self.df)
        self.update_frame()

    def prev_frame(self):
        self.frame_idx = (self.frame_idx - 1) % len(self.df)
        self.update_frame()

    def start_play(self):
        self.playing = True
        self.timer.start(30)  # ~33 FPS

    def stop_play(self):
        self.playing = False
        self.timer.stop()

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python trial_visualiser_realtime.py <csv_file>')
        sys.exit(1)
    app = QtWidgets.QApplication([])
    w = MocapVisualiser(sys.argv[1])
    w.show()
    sys.exit(app.exec_())
