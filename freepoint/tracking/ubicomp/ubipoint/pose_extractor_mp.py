import sys
from time import sleep
sys.path.insert(1, "../../tracking")
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision as mpv
import numpy as np
import pandas as pd
import cv2 as cv
from rich.console import Console
from threading import Thread
from queue import Queue
import TrackingVisualiser as tv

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

    def get_hand_markers(world_markers, image_markers, lm_key):
        lm_3d = world_markers[lm_key]
        lm_2d = image_markers[lm_key]
        return {
            "3d": np.array([lm_3d.x, lm_3d.y, lm_3d.z]),
            "2d": np.array([lm_2d.x, lm_2d.y, lm_2d.z])
        }

    

# class BodyProcessor(Thread):
class BodyProcessor():

    LANDMARKS = {
        0 :  ("nose", (100/255, 100/255, 255/255), "head"),
        1 :  ("left eye (inner)", (100/255, 100/255, 255/255), "head"),
        2 :  ("left eye", (100/255, 100/255, 255/255), "head"),
        3 :  ("left eye (outer)", (100/255, 100/255, 255/255), "head"),
        4 :  ("right eye (inner)", (100/255, 100/255, 255/255), "head"),
        5 :  ("right eye", (100/255, 100/255, 255/255), "head"),
        6 :  ("right eye (outer)", (100/255, 100/255, 255/255), "head"),
        7 :  ("left ear", (100/255, 100/255, 255/255), "head"),
        8 :  ("right ear", (100/255, 100/255, 255/255), "head"),
        9 :  ("mouth (left)", (100/255, 100/255, 255/255), "head"),
        10 : ("mouth (right)", (100/255, 100/255, 255/255), "head"),
        11 : ("left shoulder", (255/255, 100/255, 100/255), "l_arm"),
        12 : ("right shoulder", (100/255, 255/255, 100/255), "r_arm"),
        13 : ("left elbow", (255/255, 100/255, 100/255), "l_arm"),
        14 : ("right elbow", (100/255, 255/255, 100/255), "r_arm"),
        15 : ("left wrist", (255/255, 100/255, 100/255), "l_arm"),
        16 : ("right wrist", (100/255, 255/255, 100/255), "r_arm"),
        17 : ("left pinky", (255/255, 100/255, 100/255), "l_arm"),
        18 : ("right pinky", (100/255, 255/255, 100/255), "r_arm"),
        19 : ("left index", (255/255, 100/255, 100/255), "l_arm"),
        20 : ("right index", (100/255, 255/255, 100/255), "r_arm"),
        21 : ("left thumb", (255/255, 100/255, 100/255), "l_arm"),
        22 : ("right thumb", (100/255, 255/255, 100/255), "r_arm"),
        23 : ("left hip", (100/255, 100/255, 100/255), "legs"),
        24 : ("right hip", (100/255, 100/255, 100/255), "legs"),
        25 : ("left knee", (100/255, 100/255, 100/255), "legs"),
        26 : ("right knee", (100/255, 100/255, 100/255), "legs"),
        27 : ("left ankle", (100/255, 100/255, 100/255), "legs"),
        28 : ("right ankle", (100/255, 100/255, 100/255), "legs"),
        29 : ("left heel", (100/255, 100/255, 100/255), "legs"),
        30 : ("right heel", (100/255, 100/255, 100/255), "legs"),
        31 : ("left foot index", (100/255, 100/255, 100/255), "legs"),
        32 : ("right foot index", (100/255, 100/255, 100/255), "legs")
    }

    def __init__(self, options: PoseLandmarkerOptions):
        self.options = options

    def process(self, rgb_image: np.ndarray) -> PoseLandmarkerResult:
        # Convert the image to RGB format
        # Create a PoseLandmarker instance
        with PoseLandmarker.create_from_options(self.options) as pose_landmarker:
            # Process the image and get the results
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

            result = pose_landmarker.detect(mp_image)
            for pose in result.pose_world_landmarks:
                world_markers = np.zeros((len(self.LANDMARKS.keys()), 3))
                segments = ["body" for x in range(world_markers.shape[0])]
                colors = [(100/255, 100/255, 100/255) for x in range(world_markers.shape[0])]
                for lm_id, lm_meta in self.LANDMARKS.items():
                    lm_name, lm_colour, lm_segment = lm_meta
                    landmark = pose[lm_id]
                    world_markers[lm_id, :] = np.array([landmark.x, landmark.y, landmark.z])
                    segments[lm_id] = lm_segment
                    colors[lm_id] = lm_colour
                world_markers = pd.DataFrame(world_markers, columns=["X", "Y", "Z"])
                world_markers["segment"] = segments
                world_markers["colour"] = colors
            if len(result.pose_world_landmarks) < 1:
                return pd.DataFrame(columns=["X", "Y", "Z"])
            return world_markers            

def capture():
    console = Console()
    console.log("Starting Webcam")
    cap = cv.VideoCapture(0)
    console.log("Webcam Started")
    cap.set(cv.CAP_PROP_FPS, 10)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

    console.log(f"Webcam Properties set ({[cap.get(prop) for prop in [cv.CAP_PROP_FPS, cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT]]})")

    model_path = './mp_dep/pose_landmarker_lite.task'

    # Create a pose landmarker instance with the video mode:
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        min_tracking_confidence=0.7
    )
    console.log("Starting Pose Estimator")
    bp = BodyProcessor(options)
    console.log("Pose Estimator Created")

    # while True:
    ret, frame = cap.read()
    if not ret:
        console.log("Failed to capture image")
    else:
        console.log("Image captured, creating and starting visualiser")
        rgb_image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        console.log("Visualiser Running, pushing data")
        tracking_visualiser.put_raw_data((rgb_image, 0))
        bp_result = bp.process(rgb_image)
        tracking_visualiser.put_processed_data((bp_result, 0))
        console.log("Data Pushed, showing cv image")

        # sleep(100)
        tracking_visualiser.stop()
        cv.imshow(f'frame:  0', frame)

        cv.waitKey(0)

    cap.release()
    # cv.destroyAllWindows()

if __name__ == "__main__":
    tracking_visualiser = tv.TrackingVisualiser(raw_data_is_3d=False)
    tracking_visualiser.run(capture)
    
