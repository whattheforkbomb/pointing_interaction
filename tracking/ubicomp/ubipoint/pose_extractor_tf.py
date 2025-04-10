import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
import cv2 as cv
import plotly.express as px
from rich.console import Console
from rich.progress import Progress

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
console = Console()

model_path = './mp_dep/pose_landmarker_lite.task'

# Create a pose landmarker instance with the video mode:
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO)

cap = cv.VideoCapture('E:/PhD/pilot_data/2023-11-14_Precise_Single_Focused/Task 1_Miqus_13_30797.avi')

landmarks = {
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

with PoseLandmarker.create_from_options(options) as landmarker:
    frame_timestamp_ms = 0
    frame_idx = 0
    frame_rate = cap.get(cv.CAP_PROP_FPS)
    frame_length = 1000 / frame_rate
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    frame_idx = int(0.1*frame_count)
    frame_timestamp_ms = int(frame_idx * frame_length)
    seek_success = cap.set(cv.CAP_PROP_POS_FRAMES, 6100)
    print(f"Seek to frame: {frame_idx} was successful: {seek_success}")
    # print()
    # Will want to get the trial frames already extracted (should be in jsons) to only process relevant frames?
    print(f"Frame Rate: {frame_rate}, Frame Count: {frame_count}, Capture Length: {frame_count/frame_rate}s")
    with Progress() as p_bar:
        c_task = p_bar.add_task(f"Extracting Pose Data", total=frame_count)
        while cap.isOpened():
            ret, frame = cap.read()
            # if frame is read correctly ret is True
            if not ret:
                print("Can't receive frame (stream end?). Exiting ...")
                break
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            pose_landmarker_result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

            p_bar.advance(c_task, advance = 1)
            if frame_idx>6000:
                print(f"Frame: {frame_idx} - ", end="")

                for pose in pose_landmarker_result.pose_world_landmarks:
                    world_markers = np.zeros((len(landmarks.keys()), 3))
                    segments = ["body" for x in range(world_markers.shape[0])]
                    for lm_id, lm_meta in landmarks.items():
                        lm_name, lm_colour, lm_segment = lm_meta
                        landmark = pose[lm_id]
                        world_markers[lm_id, :] = np.array([landmark.x, landmark.y, landmark.z])
                        segments[lm_id] = lm_segment
                    world_markers = pd.DataFrame(world_markers, columns=["X", "Y", "Z"])
                    world_markers["segment"] = segments
                    fig = px.scatter_3d(world_markers, x='X', y='Y', z='Z', color="segment")
                    fig.show()

                for pose in pose_landmarker_result.pose_landmarks:
                    depths = [p.z for p in pose]
                    max_depth = np.min(depths)
                    min_depth = np.max(depths)
                    depth_range = min_depth - max_depth
                    for lm_id, lm_meta in landmarks.items():
                        lm_name, lm_colour, lm_segment = lm_meta
                        landmark = pose[lm_id]
                        # Get x, y, z coordinates of each landmark
                        x, y, z = landmark.x, landmark.y, landmark.z
                        print(f"{lm_name}: {landmark}")
                        
                        # Use z value to determine the color (depth-based)
                        # Normalize depth (you can adjust this based on your scene)
                        depth = int(((z-max_depth)/depth_range) * 5) + 1
                        # depth = np.clip(z, -1.0, 1.0)  # Clip z to between -1.0 and 1.0
                        
                        # Map depth value to color
                        # color = (int(255 * (1 - depth)), 0, int(255 * depth))  # Red for close, blue for far
                        
                        # Convert landmark positions to pixel coordinates
                        h, w, _ = frame.shape
                        x_pos = int(landmark.x * w)
                        y_pos = int(landmark.y * h)
                        
                        # Draw the landmark on the frame
                        cv.circle(frame, (x_pos, y_pos), 5, lm_colour, -1)
                # gray = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
                cv.imshow(f'frame:  {frame_idx}', frame)
                cv.waitKey(0)
            # if  == ord('q'):
                # break
            frame_idx = frame_idx+1
            frame_timestamp_ms = int(frame_idx*frame_length)

    cap.release()
    cv.destroyAllWindows()
    