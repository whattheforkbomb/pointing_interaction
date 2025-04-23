from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision as mpv
import numpy as np
import pandas as pd
import cv2 as cv
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from rich.console import Console
from threading import Thread, Queue

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mpv.PoseLandmarker
PoseLandmarkerOptions = mpv.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
HandLandmarker = mpv.HandLandmarker
HandLandmarkerOptions = mpv.HandLandmarkerOptions
HandLandmarkerResult = mpv.HandLandmarkerResult
VisionRunningMode = mpv.RunningMode

# pose_landmark_keys = mpv.PoseLandmarker
# hand_landmark_keys = mpv.HandLandmarker

console = Console()

body_model_path = './mp_dep/pose_landmarker_lite.task'
hand_model_path = './mp_dep/hand_landmarker.task'

# cap = cv.VideoCapture('E:/PhD/pilot_data/2023-11-14_Precise_Single_Focused/Task 1_Miqus_13_30797.avi')

class POISON_PILL:
    """A special object to signal the end of processing."""
    pass



class DataVisualiser(Thread):

    def __init__(self, data_queue: Queue):
        super().__init__()
        self.queue = data_queue

    def run(self):
        fig = make_subplots(
            rows=1, cols=2,
            column_widths=[0.5, 0.5],
            row_heights=[1],
            specs=[[{"type": "image"}, {"type": "scatter"}]]
        )
        fig.add_trace(
            go.Image(z=np.zeros((480, 640, 3), dtype=np.uint8)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=[], y=[]), row=1, col=2
        )

        img_plot = fig.data[0]
        pose_plot = fig.data[1]

        fig.update_layout(
            title="Pose and Hand Tracking",
            xaxis=dict(range=[0, 640], autorange=False),
            yaxis=dict(range=[480, 0], autorange=False),
            showlegend=False,
            height=480,
            width=1280
        )
        fig.show(config={"displayModeBar": False})

        while True:
            data = self.queue.get()
            if data is POISON_PILL:
                break
            
            
            print(data)

class HandProcessor(Thread):
    LEFT_WRIST = 15
    LEFT_PINKY = 17
    LEFT_INDEX = 19

    RIGHT_WRIST = 16
    RIGHT_PINKY = 18
    RIGHT_INDEX = 20

    HAND_WRIST = 0
    HAND_INDEX_TIP = 8
    HAND_INDEX_MCP = 5
    HAND_PINKY_MCP = 7

    def __init__(self, output_queue: Queue, hand_model_path):
        super().__init__()
        self.queue = output_queue
        hand_options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=hand_model_path),
            running_mode=VisionRunningMode.LIVE_STREAM,
            num_hands=1,
            result_callback=self.process_hand
        )
        self.hand_landmarker = HandLandmarker.create_from_options(hand_options)
    
    def run(self):
        while True:
            result

    def get_hand_markers(world_markers, image_markers, lm_key):
        lm_3d = world_markers[lm_key]
        lm_2d = image_markers[lm_key]
        return {
            "3d": np.array([lm_3d.x, lm_3d.y, lm_3d.z]),
            "2d": np.array([lm_2d.x, lm_2d.y, lm_2d.z])
        }

    def process_hand(self, hand_result, output_image: mp.Image, timestamp_ms: int):
        if len(hand_result.hand_landmarks) > 0:
            world_markers = hand_result.hand_world_landmarks[0]
            frame_markers = hand_result.hand_landmarks[0]
            handedness = hand_result.handedness[0][0]
            print(f"Hand detected is {handedness.score} the {handedness.category_name} hand")

            hand_wrist = self.get_hand_markers(world_markers, frame_markers, self.HAND_WRIST)
            pinky_mcp  = self.get_hand_markers(world_markers, frame_markers, self.HAND_PINKY_MCP)
            index_mcp  = self.get_hand_markers(world_markers, frame_markers, self.HAND_INDEX_MCP)
            index_tip  = self.get_hand_markers(world_markers, frame_markers, self.HAND_INDEX_TIP)

            hand_pose = {
                "INDEX_TIP": index_tip,
                "INDEX_BASE": index_mcp,
                "PINKY_BASE": pinky_mcp,
                "WRIST": hand_wrist,
                "Handedness": (handedness.category_name, handedness.score)
            }

            wrist_origin_hand = hand_pose["WRIST"]["3d"]
            wrist_origin_body = wrist["3d"]
            # normalise hand pose data to world data based on the wrist position.
            for k in hand_pose.keys():
                if "Handedness" != k:
                    hand_pose[k]["3d_body"] = (hand_pose[k]["3d"] - wrist_origin_hand) + wrist_origin_body
                    hand_2d = hand_pose[k]["2d"]
                    crop_w = bottom_right[0] - top_left[0]
                    crop_h = bottom_right[1] - top_left[1]
                    hand_pose[k]["2d_body"] = np.array([(hand_2d[0]*crop_w)+top_left[0], (hand_2d[1]*crop_h)+top_left[0], hand_2d[2]])
            return hand_pose

class BodyProcessor(Thread):

    LANDMARKS = {
        0 :  ("nose", (100, 100, 255), "head"),
        1 :  ("left eye (inner)", (100, 100, 255), "head"),
        2 :  ("left eye", (100, 100, 255), "head"),
        3 :  ("left eye (outer)", (100, 100, 255), "head"),
        4 :  ("right eye (inner)", (100, 100, 255), "head"),
        5 :  ("right eye", (100, 100, 255), "head"),
        6 :  ("right eye (outer)", (100, 100, 255), "head"),
        7 :  ("left ear", (100, 100, 255), "head"),
        8 :  ("right ear", (100, 100, 255), "head"),
        9 :  ("mouth (left)", (100, 100, 255), "head"),
        10 : ("mouth (right)", (100, 100, 255), "head"),
        11 : ("left shoulder", (255, 100, 100), "l_arm"),
        12 : ("right shoulder", (100, 255, 100), "r_arm"),
        13 : ("left elbow", (255, 100, 100), "l_arm"),
        14 : ("right elbow", (100, 255, 100), "r_arm"),
        15 : ("left wrist", (255, 100, 100), "l_arm"),
        16 : ("right wrist", (100, 255, 100), "r_arm"),
        17 : ("left pinky", (255, 100, 100), "l_arm"),
        18 : ("right pinky", (100, 255, 100), "r_arm"),
        19 : ("left index", (255, 100, 100), "l_arm"),
        20 : ("right index", (100, 255, 100), "r_arm"),
        21 : ("left thumb", (255, 100, 100), "l_arm"),
        22 : ("right thumb", (100, 255, 100), "r_arm"),
        23 : ("left hip", (100, 100, 100), "legs"),
        24 : ("right hip", (100, 100, 100), "legs"),
        25 : ("left knee", (100, 100, 100), "legs"),
        26 : ("right knee", (100, 100, 100), "legs"),
        27 : ("left ankle", (100, 100, 100), "legs"),
        28 : ("right ankle", (100, 100, 100), "legs"),
        29 : ("left heel", (100, 100, 100), "legs"),
        30 : ("right heel", (100, 100, 100), "legs"),
        31 : ("left foot index", (100, 100, 100), "legs"),
        32 : ("right foot index", (100, 100, 100), "legs")
    }

    def __init__(self, output_queue: Queue, body_model_path: str | Path):
        super().__init__()
        self.queue = output_queue
        body_options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=body_model_path),
            running_mode=VisionRunningMode.LIVE_STREAM,
            min_tracking_confidence=0.7,
            result_callback=self.process_body
        )

        self.pose_landmarker = PoseLandmarker.create_from_options(body_options)

    def process_body(self, body_result, output_image: mp.Image, timestamp_ms: int):
        hand_markers = {
            HandProcessor.LEFT_WRIST: {},
            HandProcessor.RIGHT_WRIST: {},
            HandProcessor.LEFT_INDEX: {},
            HandProcessor.RIGHT_INDEX: {},
            HandProcessor.LEFT_PINKY: {},
            HandProcessor.RIGHT_PINKY: {}
        }
        
        for pose in body_result.pose_world_landmarks:
            world_markers = np.zeros((len(self.LANDMARKS.keys()), 3))
            segments = ["body" for x in range(world_markers.shape[0])]
            colors = [(100, 100, 100) for x in range(world_markers.shape[0])]
            for lm_id, lm_meta in self.LANDMARKS.items():
                lm_name, lm_colour, lm_segment = lm_meta
                landmark = pose[lm_id]
                world_markers[lm_id, :] = np.array([landmark.x, landmark.y, landmark.z])
                segments[lm_id] = lm_segment
                colors[lm_id] = lm_colour
                if lm_id in hand_markers:
                    hand_markers[lm_id]["3d"] = np.array([landmark.x, landmark.y, landmark.z])
            world_markers = pd.DataFrame(world_markers, columns=["X", "Y", "Z"])
            world_markers["segment"] = segments
            world_markers["color"] = colors

        landmark_points = []
        for pose in body_result.pose_landmarks:
            depths = [p.z for p in pose]
            max_depth = np.min(depths)
            min_depth = np.max(depths)
            depth_range = min_depth - max_depth
            for lm_id, lm_meta in self.LANDMARKS.items():
                lm_name, lm_colour, lm_segment = lm_meta
                landmark = pose[lm_id]
                # Get x, y, z coordinates of each landmark
                x, y, z = landmark.x, landmark.y, landmark.z
                print(f"{lm_name}: {landmark}")
                # If this marker belongs to a hand, and is visible in the frame, extract such that we can run further hand pose detection
                if lm_id in hand_markers and landmark.presence > 0.7 and landmark.visibility > 0.7:
                    hand_markers[lm_id]["2d"] = np.array([x, y, z])
                # Use z value to determine the color (depth-based)
                # Normalize depth (you can adjust this based on your scene)
                depth = int(((z-max_depth)/depth_range) * 5) + 1
                # depth = np.clip(z, -1.0, 1.0)  # Clip z to between -1.0 and 1.0
                
                # Map depth value to color
                # color = (int(255 * (1 - depth)), 0, int(255 * depth))  # Red for close, blue for far
                
                # Convert landmark positions to pixel coordinates
                h = output_image.height
                w = output_image.width
                x_pos = int(landmark.x * w)
                y_pos = int(landmark.y * h)
                
                # Draw the landmark on the frame
                landmark_points.append((output_image.numpy_view(), (x_pos, y_pos), depth, lm_colour, -1))

            process_left_hand = "2d" in hand_markers[HandProcessor.LEFT_WRIST] and "2d" in hand_markers[HandProcessor.LEFT_PINKY] and "2d" in hand_markers[HandProcessor.LEFT_INDEX]
            process_right_hand = "2d" in hand_markers[HandProcessor.RIGHT_WRIST] and "2d" in hand_markers[HandProcessor.RIGHT_PINKY] and "2d" in hand_markers[HandProcessor.RIGHT_INDEX]
            

if __name__ == "__main__":
    # Create a queue to hold the data
    queue = Queue()

    # Create the body and hand processors
    body_processor = BodyProcessor(queue, body_model_path)
    hand_processor = HandProcessor(queue, hand_model_path)

    # Start the processors
    body_processor.start()
    hand_processor.start()

    # Wait for the processors to finish
    body_processor.join()
    hand_processor.join()