import sys
from matplotlib import pyplot as plt
from matplotlib.widgets import Button, CheckButtons, Slider, RadioButtons, RangeSlider, Button
import numpy as np
from collections.abc import Iterable

hand_skeleton_graph = [
    ("black", ["WristIn", "WristOut", "HandOut", "HandIn", "Thumb1"]),
    ("red", ["WristIn", "Thumb1", "ThumbTip"]),
    ("green", ["WristIn", "HandIn", "Index2", "IndexTip"]),
    ("red", ["HandIn", "Middle2", "MiddleTip"]),
    ("green", ["HandOut", "Ring2", "RingTip"]),
    ("red", ["HandOut", "Pinky2", "PinkyTip"])
]

body_skeleton_graph = [
    ("black", ["head", "torso", "pelvis"]),
    ("red", ["torso", "l_uarm", "l_larm", "l_hand"]),
    ("green", ["torso", "r_uarm", "r_larm", "r_hand"]),
    ("red", ["pelvis", "l_thigh", "l_shank", "l_foot"]),
    ("green", ["pelvis", "r_thigh", "r_shank", "r_foot"])
]

FLAGS = ["CORRECTION", "NO_GESTURE", "WRONG_TARGET", "MULTIPLE_GESTURES", "TARGET_TRACKING", "BODY_TRACKING", "HAND_TRACKING", "GESTURE_CLIPPED", "WRONG_GESTURE"]

body_skeleton_markers = set(label for bone in body_skeleton_graph for label in bone[1])
hand_skeleton_markers = set(label for bone in hand_skeleton_graph for label in bone[1])

# provide interactive and non-interactive usage, e.g. create plot that can be tweaked manually and provide means to just generate images
class TrialVisualiser:
    def __init__(self, match_participant_perspective = False, fig_size = (16,9),
                 width=1000, depth=1000, height=1000,
                 width_offset=None, depth_offset=None, height_offset=None, render_all=False,
                 condition_levels=(["ACCURATE", "CASUAL"], ["FOCUSED", "DISTRACTED"]),
                 is_pointing=False
                ):
        self.condition_levels = condition_levels
        self.width = width
        self.height = height
        self.depth = depth
        self.render_all = render_all
        self.width_offset = width_offset if width_offset is not None else 0
        self.depth_offset = depth_offset if depth_offset is not None else 0
        self.height_offset = height_offset if height_offset is not None else 200
        self.trials = {}
        self.match_participant_perspective = match_participant_perspective
        self.fig, self.ax = plt.subplots(figsize=fig_size, subplot_kw=dict(projection="3d", focal_length=1.2, computed_zorder=False, xlabel='X', ylabel='Y', zlabel='Z'))
        self.ax.set_autoscale_on(False)
        self.ax.set_box_aspect((self.depth*2, self.width*2, self.height*2))
        self.ax.set_xlim(-self.depth, self.depth)
        self.ax.set_ylim(-self.width, self.width)
        self.ax.set_zlim(500, (self.height*2) - 500)
        self.is_pointing = is_pointing
        self.plots = {}

    def plot_target_positions(self):
        if "TARGETS" in self.plots:
            for _, plot in self.plots["TARGETS"].items():
                if type(plot) is list:
                    for p in plot:
                        if type(p) is list:
                            for point in p:
                                point.remove()
                        else:
                            p.remove()
                else:
                    plot.remove()

        self.active_target_id = self.trials[self.condition][self.trial_idx]["TARGETS"]["ACTIVE"]
        if self.active_target_id is None or self.active_target_id == "99999":
            self.ax.set_xlim(-self.depth, self.depth)
            self.ax.set_ylim(-self.width, self.width)
            head = self.trials[self.condition][self.trial_idx]["FULL"].loc[self.frame, "head Z"] if "head Z" in self.trials[self.condition][self.trial_idx]["FULL"] else 1500
            self.ax.set_zlim(head-(self.height + self.height_offset), head+(self.height + self.height_offset))
            self.ax.view_init(azim=170, elev=10)
            return
        active_target_key =  self.active_target_id
        self.active_target = self.trials[self.condition][self.trial_idx]["TARGETS"][active_target_key[:4]]

        self.plots["TARGETS"] = {
            "PLANES": [],
            "LABELS": [],
        }

        subtarget = self.active_target.subtarget
        target_mesh = self.active_target.get_surface()
        if subtarget is None:
            subtarget = self.active_target.get_subtarget(int(active_target_key[-2]))

        if self.active_target.override is not None:
            target_mesh = self.active_target.override.get_surface()
            subtarget = self.active_target.override.subtarget
        
        if not np.any(np.isnan(target_mesh[0])):
            self.plots["TARGETS"]["PLANES"].append(self.ax.plot_surface(*target_mesh, color="black", zorder=10))
            self.plots["TARGETS"]["PLANES"].append(self.ax.plot(*self.active_target.get_border(),color="green", zorder=50))
            self.plots["TARGETS"]["LABELS"] = self.ax.text(self.active_target.top_right.x, self.active_target.top_right.y, self.active_target.top_right.z, active_target_key, color="black", zorder=100)
            self.plots["TARGETS"]["LED"] = self.ax.scatter(subtarget.x, subtarget.y, subtarget.z, color="lime", s=5, zorder=80)
        else:
            print("Unable to render target as it does not contain a valid position")

        if self.show_target_array:
            for target_key, target in self.trials[self.condition][self.trial_idx]["TARGETS"].items():
                if target_key not in {"ACTIVE", active_target_key}:
                    if not np.isnan(target.top_right.x):
                        target_mesh = target.get_surface()
                        self.plots["TARGETS"]["PLANES"].append(self.ax.plot_surface(*target_mesh, color="black", zorder=10))
                        self.plots["TARGETS"]["LABELS"] = self.ax.text(target.top_right.x, target.top_right.y, target.top_right.z, target_key, color="black", zorder=100)
                    if target.override is not None:
                        override_mesh = target.override.get_surface()
                        self.plots["TARGETS"]["PLANES"].append(self.ax.plot_surface(*override_mesh, color="blue", alpha=0.4 , zorder=10))
            
        if not self.match_participant_perspective:
            self.ax.set_xlim(-self.depth, self.depth)
            self.ax.set_ylim(-self.width, self.width)
            head = self.trials[self.condition][self.trial_idx]["FULL"].loc[self.frame, "head Z"] if "head Z" in self.trials[self.condition][self.trial_idx]["FULL"] else 1500
            self.ax.set_zlim(head-(self.height + self.height_offset), head+(self.height + self.height_offset))
            t = self.active_target if self.active_target.override is None else self.active_target.override
            self.ax.view_init(azim=t.orientation.yaw, elev=-t.orientation.pitch)

    def get_head_rotation(self, segment, joint, axis, local_coord_len):
        angle = segment - joint
        return 90 - np.rad2deg(np.arccos(angle[axis] / local_coord_len))

    def get_axis_angle(self, axis, inverse=False):
        angle = np.nan
        if axis > 1:
            angle = (np.pi/2) + np.arcsin(axis-1)
        elif axis < -1:
            angle = -(np.pi/2) + np.arcsin(axis+1)
        else:
            angle = np.arcsin(axis)

        angle = np.rad2deg(angle)
        if inverse:
            angle = 0 - angle
        return angle

    def plot_body(self):
        local_coord_len = 50
        prefix = "BODY_JOINTS"

        def clear_old_bones(seg_labels = None):
            if seg_labels is None:
                seg_labels = [k for k in self.plots[prefix].keys()]
            for seg_label in seg_labels:
                seg = self.plots[prefix][seg_label]
                if type(seg) is list:
                    for i in seg:
                        i.remove
                else:
                    self.plots[prefix][seg_label].remove()
                del self.plots[prefix][seg_label]

        def clear_old():
            for side in ["LH_LIndexTip", "RH_RIndexTip"]:
                if f"{side}_HFRC_VECTOR" in self.plots[prefix]:
                    self.plots[prefix][f"{side}_HFRC_VECTOR"].remove()
                    del self.plots[prefix][f"{side}_HFRC_VECTOR"]

        joint_frame = self.trials[self.condition][self.trial_idx]["FULL"].iloc[self.frame]
        joints = [label for label in body_skeleton_markers if f"{label} X" in joint_frame]
        if not self.render_all and len(joints) < 1:
            clear_old_bones()
            clear_old()
            return
        
        x = joint_frame[[f"{label} X" for label in joints]]
        y = joint_frame[[f"{label} Y" for label in joints]]
        z = joint_frame[[f"{label} Z" for label in joints]]
        if prefix not in self.plots: 
            self.plots[prefix] = {}
        
        for i in range(x.shape[0]):
            if np.isnan(x.iloc[i]) or np.isnan(y.iloc[i]) or np.isnan(z.iloc[i]):
                x.iloc[i] = np.nan
                y.iloc[i] = np.nan
                z.iloc[i] = np.nan
        x.dropna()
        y.dropna()
        z.dropna()

        gesture_side = self.trials[self.condition][self.trial_idx]["P_WINDOWS"].get("GESTURE", {}).get("HAND", None)
        # print(f"Gesture Side: {gesture_side} - {self.trials[self.condition][self.trial_idx]['P_WINDOWS']}")
        if self.is_pointing:
            for marker_label, side in [("LH_LIndexTip", "LEFT"), ("RH_RIndexTip", "RIGHT")]:
                if (gesture_side == side or gesture_side is None) and f"{marker_label} X" in joint_frame:
                    fingertip = joint_frame[[f"{marker_label} {axis}" for axis in ["X", "Y", "Z"]]].values
                    head = joint_frame[[f"head {axis}" for axis in ["X", "Y", "Z"]]].values
                    direction = fingertip - head
                    direction_mag = np.linalg.norm(direction)
                    direction = direction / direction_mag

                    direction = head + (direction * 2000)

                    if f"{marker_label}_HFRC_VECTOR" not in self.plots[prefix]:
                        ray_plot = self.ax.plot([head[0], direction[0]], [head[1], direction[1]], [head[2], direction[2]], color="blue", linestyle="dashed", zorder=80)
                        self.plots[prefix][f"{marker_label}_HFRC_VECTOR"] = ray_plot[0]
                    else:
                        self.plots[prefix][f"{marker_label}_HFRC_VECTOR"].set_data(
                            [head[0], direction[0]], 
                            [head[1], direction[1]]
                        )
                        self.plots[prefix][f"{marker_label}_HFRC_VECTOR"].set_3d_properties([head[2], direction[2]])

        if "TORSO_NORMAL" in self.plots[prefix]:
            self.plots[prefix]["TORSO_NORMAL"].remove()
            del self.plots[prefix]["TORSO_NORMAL"]

        for colour, segments in body_skeleton_graph:
            bones = [[]]
            for segment in segments:
                if f"{segment} X" in x:
                    bones[-1].append(segment)
                else:
                    bones.append([])
            seg_labels = set()
            for bone in bones:
                if len(bone) > 0:
                    joints = [[f"{b} {axis}" for b in bone] for axis in ["X", "Y", "Z"]]
                    seg_label = f"{bone[0]} - {bone[1]}"
                    seg_labels.add(seg_label)
                    if seg_label in self.plots[prefix] and not self.render_all:
                        self.plots[prefix][seg_label].set_data(
                            x[joints[0]].values, 
                            y[joints[1]].values
                        )
                        self.plots[prefix][seg_label].set_3d_properties(z[joints[2]].values)
                    else:
                        seg_plot = self.ax.plot(x[joints[0]], y[joints[1]], z[joints[2]], color=colour, zorder=80)
                        self.plots[prefix][seg_label] = seg_plot[0]
        old_segments = seg_labels - set(self.plots[prefix].keys())
        if not self.render_all and len(old_segments) > 0:
            clear_old_bones(old_segments)

    def plot_hand_markers(self, prefix, acc_label):
        def clear_old_bones(seg_labels = None):
            if seg_labels is None:
                seg_labels = [k for k in self.plots[prefix].keys()]
            for seg_label in seg_labels:
                seg = self.plots[prefix][seg_label]
                if type(seg) is list:
                    for i in seg:
                        i.remove
                else:
                    self.plots[prefix][seg_label].remove()
                del self.plots[prefix][seg_label]

        markers = self.trials[self.condition][self.trial_idx]["FULL"].iloc[self.frame]
        x_markers = markers[[f"{prefix}{label} X" for label in hand_skeleton_markers if f"{prefix}{label} X" in markers]].replace(0, np.nan)
        y_markers = markers[[f"{prefix}{label} Y" for label in hand_skeleton_markers if f"{prefix}{label} Y" in markers]].replace(0, np.nan)
        z_markers = markers[[f"{prefix}{label} Z" for label in hand_skeleton_markers if f"{prefix}{label} Z" in markers]].replace(0, np.nan)
        
        if prefix not in self.plots:
            self.plots[prefix] = {}
        
        for i in range(x_markers.shape[0]):
            if np.isnan(x_markers.iloc[i]) or np.isnan(y_markers.iloc[i]) or np.isnan(z_markers.iloc[i]):
                x_markers.iloc[i] = np.nan
                y_markers.iloc[i] = np.nan
                z_markers.iloc[i] = np.nan
        x_markers.dropna()
        y_markers.dropna()
        z_markers.dropna()

        seg_labels = set()
        for colour, segments in hand_skeleton_graph:
            bones = [[]]
            for segment in segments:
                if f"{prefix}{segment} X" in x_markers:
                    bones[-1].append(f"{prefix}{segment}")
                else:
                    bones.append([])
            for bone in bones:
                if len(bone) > 0:
                    seg_label = f"{bone[0]}"
                    seg_labels.add(seg_label)
                    joints = [[f"{b} {axis}" for b in bone] for axis in ["X", "Y", "Z"]]
                    if seg_label in self.plots[prefix]:
                        self.plots[prefix][seg_label].set_data(
                            x_markers[joints[0]].values, 
                            y_markers[joints[1]].values
                        )
                        self.plots[prefix][seg_label].set_3d_properties(z_markers[joints[2]].values)
                    else:
                        self.plots[prefix][seg_label] = self.ax.plot(x_markers[joints[0]], y_markers[joints[1]], z_markers[joints[2]], color=colour)[0]
        old_segments = seg_labels - set(self.plots[prefix].keys())
        if len(old_segments) > 0 and not self.render_all:
            clear_old_bones(old_segments)

    def process_flag(self, flag):
        self.overriden = True
        if "GESTURE" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]:
            self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"] = {"FLAGS": {}, "START": [], "END": [], "HOLD": []}
        if flag not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["FLAGS"]:
            print(f"Adding Flag: {flag}")
            self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["FLAGS"][flag] = True
        else:
            print(f"Removing Flag: {flag}")
            self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["FLAGS"].pop(flag)
    
    def process_select(self, label, side):
        self.overriden = True

        if self.trials[self.condition][self.trial_idx]["P_WINDOWS"].get("GESTURE", {}).get("HAND", None) == side:
            print("Deselecting")
            del self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]
            self.controls[f"{label}_SELECT"].label.set_text(f"{label}")
        else:
            print(f"Selecting")
            opposite = "RIGHT" if label == "LEFT" else "LEFT"
            self.controls[f"{label}_SELECT"].label.set_text(f"{label} - SELECTED")
            self.controls[f"{opposite}_SELECT"].label.set_text(opposite)

            if "GESTURE" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]:
                self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"] = { "HAND": side if self.condition[1] != "BOTH" else "BOTH", "FLAGS": {} }
            
            if self.is_pointing:
                if "START" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"] or len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["START"]) < 2:
                    self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["START"] = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["START"]
                if "HOLD" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"] or len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"]) < 2:
                    self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"] = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["HOLD"]
                if "END" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"] or len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["END"]) < 2:
                    self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["END"] = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["END"]
            else:
                if "START" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"] or len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["START"]) < 1:
                    self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["START"] = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["START"]
                if "HOLD" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]:
                    self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"] = []
                if "END" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"] or len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["END"]) < 1:
                    self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["END"] = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["END"]

    def process_pointing_window_change(self, side, ballistic_idx, start, end):
        hand = side
        opposite = "LEFT" if hand == "RIGHT" else "RIGHT"
        if "GESTURE" not in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]:
            self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"] = {"FLAGS": {}, "START": [], "END": [], "HOLD": []}
        start_changed = start != self.ballistic_ranges[side][ballistic_idx][0]
        end_changed = end != self.ballistic_ranges[side][ballistic_idx][1]
        if self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"].get("HAND", None) != hand:
            self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HAND"] = hand if self.condition[1] != "BOTH" else "BOTH"
            self.controls[f"{hand}_SELECT"].label.set_text(f"{hand} - SELECTED")
            self.controls[f"{opposite}_SELECT"].label.set_text(opposite)

        if self.is_pointing:
            if ballistic_idx == 0:
                self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["START"] = [start, end]
                hold_end = end + 1
                if len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"]) > 0:
                    hold_end = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"][-1] 
                elif len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side].get("END", [])) > 0:
                    hold_end = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["END"][0]
                self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"] = [end, hold_end]
                if len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"].get("END", [])) < 1 and len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"].get("END", [])) == 2:
                    self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["END"] = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["END"].copy()
            else:
                if len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"].get("START", [])) < 1 and len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"].get("START", [])) == 2:
                    self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["START"] = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["START"].copy()
                hold_start = start - 1
                if len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"]) > 0:
                    hold_start = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"][0] 
                elif len(self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side].get("START", [])) > 0:
                    hold_start = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"][side]["START"][-1]
                self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["HOLD"] = [hold_start, start]
                self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["END"] = [start, end]
        else:
            self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["START"] = [start]
            self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]["END"] = [end]
            
        self.overriden = True
        self.ballistic_ranges[side][ballistic_idx] = (start, end)
        frame = start if start_changed else (end if end_changed else self.frame)
        if frame != self.frame:
            self.update_frame(frame)

    def plot_motion_graph(self, new_trial):
        motion_x = 0
        gesture = None
        gesture_side = None
        flags = {}
        if "GESTURE" in self.trials[self.condition][self.trial_idx]["P_WINDOWS"]:
            gesture = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["GESTURE"]
            gesture_side = gesture["HAND"] if "HAND" in gesture else None
            flags = gesture["FLAGS"]

        if new_trial:
            self.controls[f"FLAGS"].eventson = False
            for f_idx, flag in enumerate(FLAGS):
                self.controls[f"FLAGS"].set_active(f_idx, flag in flags)
            self.controls[f"FLAGS"].eventson = True

        for label in ["LEFT", "RIGHT"]:            
            for motion in ["Velocity"]:#, "Acceleration"]:
                prefix = f"{label}_{motion}"
                if not self.render_all and prefix in self.plots and "VLINE" in self.plots[prefix] and len(self.plots[prefix]["AX"].lines) > 0:
                    try:
                        self.plots[prefix]["VLINE"].remove()
                    except Exception:
                        pass

                frame_count = self.trials[self.condition][self.trial_idx]["FULL"].shape[0]
                if not self.render_all and new_trial and prefix in self.plots:
                    for line in self.plots[prefix]["AX"].lines:
                        line.remove()
                    if "BALLISTIC_0" in self.plots[prefix]:
                        try:
                            self.plots[prefix]["BALLISTIC_0"].remove()
                        except Exception:
                            print(f"Unable to remove BALLISTIC_0 from {prefix} graph")
                    if "HOLD" in self.plots[prefix]:
                        try:
                            self.plots[prefix]["HOLD"].remove()
                        except Exception:
                            print(f"Unable to remove HOLD from {prefix} graph")
                    if "BALLISTIC_1" in self.plots[prefix]:
                        try:
                            self.plots[prefix]["BALLISTIC_1"].remove()
                        except Exception:
                            print(f"Unable to remove BALLISTIC_1 from {prefix} graph")
                if prefix not in self.plots:
                    self.plots[prefix] = {
                        "AX": self.fig.add_axes([0.65, 0.7-motion_x, 0.3, 0.1]),
                        # "IGNORE": self.fig.add_axes([0.55, 0.7-motion_x+0.1, 0.1, 0.1]),
                        "SELECT": self.fig.add_axes([0.55, 0.7-motion_x, 0.1, 0.1]),
                        "START": self.fig.add_axes([0.65, 0.7-motion_x-0.05, 0.3, 0.01]),
                        "END": self.fig.add_axes([0.65, 0.7-motion_x-0.075, 0.3, 0.01])
                    }
                    # self.controls[f"{label}_IGNORE"] = Button(self.plots[prefix]["IGNORE"], "IGNORE")
                    # self.controls[f"{label}_IGNORE"].on_clicked(lambda x, label=label, side=label: self.process_ignore(label, side))
                    self.controls[f"{label}_SELECT"] = Button(self.plots[prefix]["SELECT"], label)
                    self.controls[f"{label}_SELECT"].on_clicked(lambda x, label=label, side=label: self.process_select(label, side))
                    self.ballistic_ranges[label] = [(0,frame_count), (0,frame_count)]
                    if not self.render_all:
                        self.controls[f"{label}_START_RANGE"] = RangeSlider(self.plots[prefix]["START"], "Ballistic 0", 0, frame_count-1, valstep=1)
                        self.controls[f"{label}_START_RANGE"].on_changed(lambda vals, side=label: self.process_pointing_window_change(side, 0, vals[0], vals[1]))
                        if self.is_pointing:
                            self.controls[f"{label}_END_RANGE"] = RangeSlider(self.plots[prefix]["END"], "Ballistic 1", 0, frame_count-1, valstep=1)
                            self.controls[f"{label}_END_RANGE"].on_changed(lambda vals, side=label: self.process_pointing_window_change(side, 1, vals[0], vals[1]))
                if new_trial:
                    label_text = f"{label} - SELECTED" if self.trials[self.condition][self.trial_idx]["P_WINDOWS"].get("GESTURE", {}).get("HAND", None) == label else label
                    self.controls[f"{label}_SELECT"].label.set_text(label_text)
                    if f"{label[0].lower()}_hand_vel" in self.trials[self.condition][self.trial_idx]["FULL"]: 
                        if motion == "Velocity":
                            windows = self.trials[self.condition][self.trial_idx]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"]
                            smoothed = self.trials[self.condition][self.trial_idx]["FULL"][f"{label[0].lower()}_hand_vel"]
                            self.plots[prefix][f"{label}_{motion}_MEAN"] = self.plots[prefix]["AX"].plot(smoothed, color="black", linestyle="dashed", label="MEAN", zorder=200)
                            
                            plot_phases = False
                            if self.is_pointing and ("START" in windows[label] and "END" in windows[label]) and (len(windows[label]["START"]) == 2 and len(windows[label]["END"]) == 2) :
                                ballistic_0 = (windows[label]["START"][0], windows[label]["START"][1])
                                ballistic_1 = (windows[label]["END"][0], windows[label]["END"][1])
                                plot_phases = True
                            elif not self.is_pointing and ("START" in windows[label] and "END" in windows[label]) and (len(windows[label]["START"]) == 1 and len(windows[label]["END"]) == 1):
                                ballistic_0 = (windows[label]["START"][0], windows[label]["END"][0])
                                ballistic_1 = (0, frame_count)
                                plot_phases = True
                            else:
                                ballistic_0 = (0, frame_count)
                                ballistic_1 = (0, frame_count)

                            if self.is_pointing and gesture_side == label:
                                if len(gesture["START"]) > 1:
                                    ballistic_0 = (gesture["START"][0], gesture["START"][1])
                                if len(gesture["END"]) > 1:
                                    ballistic_1 = (gesture["END"][0], gesture["END"][1])
                                plot_phases = True
                            elif not self.is_pointing and gesture_side == label:
                                if len(gesture["START"]) == 1 and len(gesture["END"]) == 1:
                                    ballistic_0 = (gesture["START"][0], gesture["END"][0])

                            if plot_phases:
                                self.plots[prefix]["BALLISTIC_0"] = self.plots[prefix]["AX"].axvspan(ballistic_0[0], ballistic_0[1], facecolor='firebrick', alpha=0.5)
                                self.plots[prefix][f"EDGE START-0"] = self.plots[prefix]["AX"].axvline(ballistic_0[0], linestyle="-", color='cyan')
                                self.plots[prefix][f"EDGE START-1"] = self.plots[prefix]["AX"].axvline(ballistic_0[1], linestyle="-", color='cyan')
                                if self.is_pointing:
                                    self.plots[prefix]["HOLD"] = self.plots[prefix]["AX"].axvspan(ballistic_0[1], ballistic_1[0], facecolor='greenyellow', alpha=0.5)
                                    self.plots[prefix]["BALLISTIC_1"] = self.plots[prefix]["AX"].axvspan(ballistic_1[0], ballistic_1[1], facecolor='lightsteelblue', alpha=0.5)
                                    self.plots[prefix][f"EDGE END-0"] = self.plots[prefix]["AX"].axvline(ballistic_1[0], linestyle="-", color='purple')
                                    self.plots[prefix][f"EDGE END-1"] = self.plots[prefix]["AX"].axvline(ballistic_1[1], linestyle="-", color='purple')
                            
                            self.ballistic_ranges[label][0] = ballistic_0
                            self.ballistic_ranges[label][1] = ballistic_1
                            if not self.render_all:
                                self.controls[f"{label}_START_RANGE"].eventson = False
                                self.controls[f"{label}_START_RANGE"].set_val(ballistic_0)
                                self.controls[f"{label}_START_RANGE"].eventson = True
                                if self.is_pointing:
                                    self.controls[f"{label}_END_RANGE"].eventson = False
                                    self.controls[f"{label}_END_RANGE"].set_val(ballistic_1)
                                    self.controls[f"{label}_END_RANGE"].eventson = True
                    self.plots[prefix]["AX"].set_xbound(0, self.trials[self.condition][self.trial_idx]["FULL"].shape[0])
                    self.plots[prefix]["AX"].set_ybound(-1, 3)
                    
                if not self.render_all:
                    self.plots[prefix]["VLINE"] = self.plots[prefix]["AX"].axvline(self.frame)
            motion_x += 0.3

    # Bind to radio buttons + button
    def update_condition(self, accuracy, distraction, trial = 0, frame = None, previous_trial = None):
        self.condition = (accuracy, distraction)
        if self.condition not in self.trials:
            print(f"{self.condition} not a valid compound condition")
            return None
        if not self.animated:
            self.trial_slider.valmax = len(self.trials[self.condition]) - 1
            self.trial_slider.valstep = range(len(self.trials[self.condition]))
            self.trial_slider.ax.set_xlim(self.trial_slider.valmin, self.trial_slider.valmax)

        self.override(None)
        self.update_trial(trial, frame, previous_trial)
        return None
    
    def use_estimated_gesture_window(self, previous_trial):
        # no gesture was defined
        if "GESTURE" not in self.trials[self.condition][previous_trial]["P_WINDOWS"]:
            left = self.trials[self.condition][previous_trial]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"]["LEFT"]
            right = self.trials[self.condition][previous_trial]["P_WINDOWS"]["ESTIMATED_GESTURE_WINDOWS"]["RIGHT"]
            gesture = {
                "FLAGS": {},
                "HAND": "LEFT",
                "START": left.get("START", []),
                "HOLD": left.get("HOLD", []),
                "END": left.get("END", [])
            }
            if self.is_pointing:
                if len(gesture["START"]) < 2 or len(gesture["HOLD"]) < 2 or len(gesture["END"]) < 2:
                    gesture["START"] = right.get("START", [])
                    gesture["HOLD"] = right.get("HOLD", [])
                    gesture["END"] = right.get("END", [])
                    gesture["HAND"] = "RIGHT"
                # Do not default if valid options in both hands
                elif len(right.get("START", [])) == 2 or len(right.get("HOLD", [])) == 2 or len(right.get("END", [])) == 2:
                    gesture["START"] = []
                    gesture["HOLD"] = []
                    gesture["END"] = []
                
                if len(gesture["START"]) == 2 or len(gesture["HOLD"]) == 2 or len(gesture["END"]) == 2:
                    print(f"Defaulting the gesture metadata to the estimated values as no gesture defined while a suitable estimation exists. | {self.condition} {previous_trial} {gesture['HAND']}")
                    self.trials[self.condition][previous_trial]["P_WINDOWS"]["GESTURE"] = gesture.copy()
                    self.overriden = True
            else:
                if len(gesture["START"]) < 1 or len(gesture["END"]) < 1:
                    gesture["START"] = right.get("START", [])
                    gesture["HOLD"] = right.get("HOLD", [])
                    gesture["END"] = right.get("END", [])
                    gesture["HAND"] = "RIGHT"
                # Do not default if valid options in both hands
                elif len(right.get("START", [])) == 1 or len(right.get("END", [])) == 1:
                    gesture["START"] = []
                    gesture["HOLD"] = []
                    gesture["END"] = []
                
                if len(gesture["START"]) == 1 or len(gesture["END"]) == 1:
                    print(f"Defaulting the gesture metadata to the estimated values as no gesture defined while a suitable estimation exists. | {self.condition} {previous_trial} {gesture['HAND']}")
                    self.trials[self.condition][previous_trial]["P_WINDOWS"]["GESTURE"] = gesture.copy()
                    self.overriden = True



    def update_trial(self, i, frame = None, previous_trial = None):
        self.playing = None
        if previous_trial is not None:
            self.use_estimated_gesture_window(previous_trial)
        self.override(None)
        
        if i >= len(self.trials[self.condition]) or i < 0:
            print("No next trial")
            return None
            
        self.trial_idx = i
        
        self.new_trial = True
        print(f"Loading trial: {self.condition} - {self.trial_idx}")
        self.recording_idx = self.trials[self.condition][self.trial_idx]["FULL"].index.values[0] if self.trials[self.condition][self.trial_idx]["FULL"].shape[0] > 0 else 0
        if not self.animated and self.trials[self.condition][self.trial_idx]["FULL"].shape[0] > 0:
            self.frame_slider.valmax = self.trials[self.condition][self.trial_idx]["FULL"].shape[0] - 1
            self.frame_slider.valstep = range(self.trials[self.condition][self.trial_idx]["FULL"].shape[0])
            self.frame_slider.ax.set_xlim(self.frame_slider.valmin, self.frame_slider.valmax)
            self.trial_slider.eventson = False
            self.trial_slider.set_val(self.trial_idx)
            self.trial_slider.eventson = True
            self.fig.suptitle(f"Particpant: {self.participant} - Trial: {self.trial_idx}")
        self.update_frame(frame if frame is not None else self.trials[self.condition][self.trial_idx]["FULL"].shape[0] // 2)
        self.new_trial = False
        return None

    def update_frame(self, i, side = None):
        def flatten(xs):
            for x in xs:
                if isinstance(x, Iterable) and not isinstance(x, (str, bytes)):
                    if isinstance(x, dict):
                        yield from flatten(x.values())
                    else:
                        yield from flatten(x)
                else:
                    yield x

        self.frame = i
        if self.frame_slider is not None and self.frame_slider.val != self.frame:
            self.frame_slider.eventson = False
            self.frame_slider.set_val(self.frame)
            self.frame_slider.eventson = True
        update_graphs = self.new_trial
        if side is not None:
            self.side = side
            update_graphs = True
        
        if self.new_trial and not self.render_all:
            self.plot_target_positions()

        if self.trials[self.condition][self.trial_idx]["FULL"].shape[0] > 0:
            self.plot_motion_graph(update_graphs)
            self.plot_hand_markers("RH_R", "RIGHT")
            self.plot_hand_markers("LH_L", "LEFT")
            self.plot_body()
        artists = list(flatten(self.plots.values()))
        return artists 

    def add_controls(self, frame_count, trial_count, condition):
        self.ballistic_ranges = {}
        self.ax.set_position([0, 0.4, 0.5, 0.6]) 
        controls = {}
        if frame_count > 0:
            frame_axes = self.fig.add_axes([0.65, 0.15, 0.3, 0.01])
            self.frame_slider = Slider(
                ax=frame_axes,
                label='Frame',
                valmin=0,
                valmax=frame_count - 1,
                valstep=range(frame_count),
                valinit=0
            ) 
            previous_frame_axes = self.fig.add_axes([0.65, 0.075, 0.08, 0.05])
            self.previous_frame_button = Button(previous_frame_axes, "prev_frame")
            self.previous_frame_button.on_clicked(lambda _: self.update_frame(self.frame-1) if self.frame > 0 else None)
            next_frame_axes = self.fig.add_axes([0.87, 0.075, 0.08, 0.05])
            self.next_frame_button = Button(next_frame_axes, "next_frame")
            self.next_frame_button.on_clicked(lambda _: self.update_frame(self.frame+1) if self.frame < self.trials[self.condition][self.trial_idx]["FULL"].shape[0]-1 else None)
            controls["FRAMES"] = self.frame_slider
            controls["PREV_FRAME"] = self.previous_frame_button
            controls["NEXT_FRAME"] = self.next_frame_button
        else:
            self.frame_slider = None


        trial_axes = self.fig.add_axes([0.05, 0.4, 0.4, 0.01])
        self.trial_slider = Slider(
            ax=trial_axes,
            label='Trial',
            valmin=0,
            valmax=trial_count - 1,
            valstep=range(trial_count),
            valinit=0
        )
        previous_trial_axes = self.fig.add_axes([0.05, 0.325, 0.1, 0.05])
        self.previous_trial_button = Button(previous_trial_axes, "prev_trial")
        self.previous_trial_button.on_clicked(lambda _: self.update_trial(self.trial_idx-1, previous_trial=self.trial_idx) if self.trial_idx > 0 else None)
        next_trial_axes = self.fig.add_axes([0.35, 0.325, 0.1, 0.05])
        self.next_trial_button = Button(next_trial_axes, "next_trial")
        self.next_trial_button.on_clicked(lambda _: self.update_trial(self.trial_idx+1, previous_trial=self.trial_idx) if self.trial_idx < len(self.trials[self.condition])-1 else None)
        controls["TRIALS"] = self.trial_slider
        controls["PREV_TRIAL"] = self.previous_trial_button
        controls["NEXT_TRIAL"] = self.next_trial_button

        flags_axis = self.fig.add_axes([0.5, 0.05, 0.1, 0.2])
        flags_axis.set_title("Trial Flags")
        self.flags_buttons = CheckButtons(flags_axis, FLAGS)
        self.flags_buttons.on_clicked(self.process_flag)
        controls[f"FLAGS"] = self.flags_buttons

        accuracy_axes = self.fig.add_axes([0.05, 0.05, 0.2, 0.25])
        print(f"Condition Levels: {self.condition_levels}")
        acc_labels = self.condition_levels[0] if trial_count > 1 else [condition[0]]
        acc_active = acc_labels.index(condition[0])
        print(f"Accuracy: {condition[0]} - {acc_active}")
        self.accuracy_radio = RadioButtons(
            ax=accuracy_axes,
            labels=acc_labels, 
            active=acc_active
        )
        controls["CONDITION_1"] = self.accuracy_radio
        
        distraction_axes = self.fig.add_axes([0.25, 0.05, 0.2, 0.25])
        focus_labels = self.condition_levels[1] if trial_count > 1 else [condition[1]]
        focus_active = focus_labels.index(condition[1])
        print(f"Focus: {condition[1]} - {focus_active}")
        self.distraction_radio = RadioButtons(
            ax=distraction_axes,
            labels=focus_labels,
            active=focus_active
        )
        controls["CONDITION_2"] = self.distraction_radio
            
        return controls

    def override(self, event):
        if self.override_callback is not None and self.overriden:
            print("Calling override callback...")
            self.override_callback(self.participant, self.condition, self.trial_idx, self.trials[self.condition][self.trial_idx]["P_WINDOWS"])
        else:
            print("Skipping override as overriden not set")
        self.overriden = False

    def on_press(self, event):
        sys.stdout.flush()
        match event.key:
            case ' ' | 'space' | 'end': 
                self.update_trial(self.trial_idx+1, previous_trial=self.trial_idx)
            case 't' | 'h' | 'home' | 'tab': 
                self.update_trial(self.trial_idx-1, previous_trial=self.trial_idx)

    def show(self, trials, participant, initial_condition, initial_trial, initial_frame = None, hand_dominance = None, eye_dominance = None, override_callback = None, show_target_array = False):
        self.participant = participant
        self.show_target_array = show_target_array
        self.trial_idx = initial_trial
        self.trials = trials
        self.animated = False
        self.override_callback = override_callback
        self.overriden = False
        self.hand_dominance = hand_dominance
        # self.eye_dominance = eye_dominance
        # print("DOMINANCE", self.hand_dominance, self.eye_dominance)
        print(participant, initial_condition, initial_trial)
        controls = self.add_controls(trials[initial_condition][initial_trial]["FULL"].shape[0], len(trials[initial_condition]), initial_condition)
        self.controls = controls
        
        self.fig.canvas.mpl_connect('key_press_event', self.on_press)
        self.update_condition(*initial_condition, initial_trial, initial_frame)
        self.fig.canvas.mpl_connect("close_event", self.override)
        if self.frame_slider is not None:
            self.frame_slider.on_changed(lambda i: self.update_frame(i))
        if len(trials[initial_condition])>1:
            self.trial_slider.on_changed(lambda i: self.update_trial(i))
            self.accuracy_radio.on_clicked(lambda i: self.update_condition(i, self.condition[1]))
            self.distraction_radio.on_clicked(lambda i: self.update_condition(self.condition[0], i))
        return controls
