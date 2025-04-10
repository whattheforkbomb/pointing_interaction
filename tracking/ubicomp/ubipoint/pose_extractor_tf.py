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

model_path = './pose_landmarker_lite.task'

# Create a pose landmarker instance with the video mode:
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO)

cap = cv.VideoCapture('E:/PhD/pilot_data/2023-11-14_Precise_Single_Focused/Task 1_Miqus_13_30797.avi')

landmarks = {
    0 : "nose",
    1 : "left eye (inner)",
    2 : "left eye",
    3 : "left eye (outer)",
    4 : "right eye (inner)",
    5 : "right eye",
    6 : "right eye (outer)",
    7 : "left ear",
    8 : "right ear",
    9 : "mouth (left)",
    10 : "mouth (right)",
    11 : "left shoulder",
    12 : "right shoulder",
    13 : "left elbow",
    14 : "right elbow",
    15 : "left wrist",
    16 : "right wrist",
    17 : "left pinky",
    18 : "right pinky",
    19 : "left index",
    20 : "right index",
    21 : "left thumb",
    22 : "right thumb",
    23 : "left hip",
    24 : "right hip",
    25 : "left knee",
    26 : "right knee",
    27 : "left ankle",
    28 : "right ankle",
    29 : "left heel",
    30 : "right heel",
    31 : "left foot index",
    32 : "right foot index"
}

with PoseLandmarker.create_from_options(options) as landmarker:
    frame_timestamp_ms = 0
    frame_idx = 0
    frame_rate = cap.get(cv.CAP_PROP_FPS)
    frame_length = 1000 / frame_rate
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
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
                    for lm_id, lm_name in landmarks.items():
                        landmark = pose[lm_id]
                        world_markers[lm_id, :] = np.array([landmark.x, landmark.y, landmark.z])
                    world_markers = pd.DataFrame(world_markers, columns=["X", "Y", "Z"])
                    fig = px.scatter_3d(world_markers, x='X', y='Y', z='Z')
                    fig.show()

                for pose in pose_landmarker_result.pose_landmarks:
                    for lm_id, lm_name in landmarks.items():
                        landmark = pose[lm_id]
                        # Get x, y, z coordinates of each landmark
                        x, y, z = landmark.x, landmark.y, landmark.z
                        print(f"{lm_name}: {landmark}")
                        
                        # Use z value to determine the color (depth-based)
                        # Normalize depth (you can adjust this based on your scene)
                        depth = np.clip(z, -1.0, 1.0)  # Clip z to between -1.0 and 1.0
                        
                        # Map depth value to color
                        color = (int(255 * (1 - depth)), 0, int(255 * depth))  # Red for close, blue for far
                        
                        # Convert landmark positions to pixel coordinates
                        h, w, _ = frame.shape
                        x_pos = int(landmark.x * w)
                        y_pos = int(landmark.y * h)
                        
                        # Draw the landmark on the frame
                        cv.circle(frame, (x_pos, y_pos), 5, color, -1)
                # gray = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
                cv.imshow(f'frame:  {frame_idx}', frame)
                cv.waitKey(0)
            # if  == ord('q'):
                # break
            frame_idx = frame_idx+1
            frame_timestamp_ms = int(frame_idx*frame_length)

    cap.release()
    cv.destroyAllWindows()
    