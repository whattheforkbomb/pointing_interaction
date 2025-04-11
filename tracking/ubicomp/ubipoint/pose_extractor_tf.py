import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision as mpv
import numpy as np
import pandas as pd
import cv2 as cv
import plotly.express as px
from rich.console import Console
from rich.progress import Progress

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mpv.PoseLandmarker
PoseLandmarkerOptions = mpv.PoseLandmarkerOptions
HandLandmarker = mpv.HandLandmarker
HandLandmarkerOptions = mpv.HandLandmarkerOptions
VisionRunningMode = mpv.RunningMode

# pose_landmark_keys = mpv.PoseLandmarker
# hand_landmark_keys = mpv.HandLandmarker

console = Console()

model_path = './mp_dep/pose_landmarker_lite.task'
hand_model_path = './mp_dep/hand_landmarker.task'

# Create a pose landmarker instance with the video mode:
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    min_tracking_confidence=0.7
)

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=hand_model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

cap = cv.VideoCapture('E:/PhD/pilot_data/2023-11-14_Precise_Single_Focused/Task 1_Miqus_13_30797.avi')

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

def process_hand(hand_markers, hand_landmarker, frame):
    image_height = frame.shape[0]
    image_width = frame.shape[1]
    image_size = np.array([image_width, image_height])

    index = hand_markers["INDEX"]
    index["2d"][0:2] = index["2d"][0:2]*image_size
    pinky = hand_markers["PINKY"]
    pinky["2d"][0:2] = pinky["2d"][0:2]*image_size
    wrist = hand_markers["WRIST"]
    wrist["2d"][0:2] = wrist["2d"][0:2]*image_size

    centre = ((index["2d"][0:2] + pinky["2d"][0:2])) // 2
    centre = centre.astype(int)
    hand_width = int(np.linalg.norm((index["2d"][0:2] - pinky["2d"][0:2])))
    hand_height = np.max([
        int(np.linalg.norm((pinky["2d"][0:2] - wrist["2d"][0:2]))),
        int(np.linalg.norm((index["2d"][0:2] - wrist["2d"][0:2])))
    ])
    hand_size = np.max([hand_width, hand_height]) * 5
    print(hand_size)
    top_left = np.clip(centre - hand_size // 2, 0, [image_width, image_height], dtype=np.int32)
    bottom_right = np.clip(centre + hand_size // 2, 0, [image_width, image_height], dtype=np.int32)

    print(top_left, bottom_right)
    
    def get_hand_markers(world_markers, image_markers, lm_key):
        lm_3d = world_markers[lm_key]
        lm_2d = image_markers[lm_key]
        return {
            "3d": np.array([lm_3d.x, lm_3d.y, lm_3d.z]),
            "2d": np.array([lm_2d.x, lm_2d.y, lm_2d.z])
        }

    hand_crop = np.copy(frame[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]])
    index_cropped = [index["2d"][0].astype(int) - top_left[0], index["2d"][1].astype(int) - top_left[1]]
    pinky_cropped = [pinky["2d"][0].astype(int) - top_left[0], pinky["2d"][1].astype(int) - top_left[1]]
    wrist_cropped = [wrist["2d"][0].astype(int) - top_left[0], wrist["2d"][1].astype(int) - top_left[1]]
    print(index["2d"][0:2], index_cropped)
    print(pinky["2d"][0:2], pinky_cropped)
    print(wrist["2d"][0:2], wrist_cropped)
    # cv.circle(hand_crop, (index["2d"][0].astype(int) - top_left[0], index["2d"][1].astype(int) - top_left[1]), 5, (255,0,0))
    # cv.circle(hand_crop, (pinky["2d"][0].astype(int) - top_left[0], pinky["2d"][1].astype(int) - top_left[1]), 5, (0,255,0))
    # cv.circle(hand_crop, (wrist["2d"][0].astype(int) - top_left[0], wrist["2d"][1].astype(int) - top_left[1]), 5, (0,0,255))
    # cv.circle(hand_crop, (centre[0] - top_left[0], centre[1] - top_left[1]), 5, (200,200,200))

    # cv.imshow(f'frame:  {frame_idx}', hand_crop)
    # cv.waitKey(0)
    # print(frame)
    # print(hand_crop)
    if hand_crop.size != 0:
        hand_mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=hand_crop)
        hand_result = hand_landmarker.detect(hand_mp_image)
        print(hand_result)
        if len(hand_result.hand_landmarks) > 0:
            world_markers = hand_result.hand_world_landmarks[0]
            frame_markers = hand_result.hand_landmarks[0]
            handedness = hand_result.handedness[0][0]
            print(f"Hand detected is {handedness.score} the {handedness.category_name} hand")

            hand_wrist = get_hand_markers(world_markers, frame_markers, HAND_WRIST)
            pinky_mcp = get_hand_markers(world_markers, frame_markers,  HAND_PINKY_MCP)
            index_mcp = get_hand_markers(world_markers, frame_markers,  HAND_INDEX_MCP)
            index_tip = get_hand_markers(world_markers, frame_markers,  HAND_INDEX_TIP)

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
        else:
            print("Could not detect hand in frame")
            return None
    else:
        print("Unable to process hand in frame")
        return None

with PoseLandmarker.create_from_options(options) as landmarker:
    with HandLandmarker.create_from_options(hand_options) as hand_landmarker:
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
                if frame_idx % 100 == 0: #frame_idx>6000:
                    print(f"Frame: {frame_idx} - ", end="")

                    hand_markers = {
                        LEFT_WRIST: {},
                        RIGHT_WRIST: {},
                        LEFT_INDEX: {},
                        RIGHT_INDEX: {},
                        LEFT_PINKY: {},
                        RIGHT_PINKY: {}
                    }

                    for pose in pose_landmarker_result.pose_world_landmarks:
                        world_markers = np.zeros((len(landmarks.keys()), 3))
                        segments = ["body" for x in range(world_markers.shape[0])]
                        colors = [(100, 100, 100) for x in range(world_markers.shape[0])]
                        for lm_id, lm_meta in landmarks.items():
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
                        fig = px.scatter_3d(world_markers, x='X', y='Y', z='Z', color="color")

                    landmark_points = []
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
                            h, w, _ = frame.shape
                            x_pos = int(landmark.x * w)
                            y_pos = int(landmark.y * h)
                            
                            # Draw the landmark on the frame
                            landmark_points.append((frame, (x_pos, y_pos), depth, lm_colour, -1))

                    process_left_hand = "2d" in hand_markers[LEFT_WRIST] and "2d" in hand_markers[LEFT_PINKY] and "2d" in hand_markers[LEFT_INDEX]
                    process_right_hand = "2d" in hand_markers[RIGHT_WRIST] and "2d" in hand_markers[RIGHT_PINKY] and "2d" in hand_markers[RIGHT_INDEX]
                    left_hand=None
                    if process_left_hand:
                        print("Processing Left Hand")
                        hm = {
                            "INDEX": hand_markers[LEFT_INDEX],
                            "PINKY": hand_markers[LEFT_PINKY],
                            "WRIST": hand_markers[LEFT_WRIST]
                        }
                        left_hand = process_hand(hm, hand_landmarker, frame)
                    right_hand=None
                    if process_right_hand:
                        print("Processing Right Hand")
                        hm = {
                            "INDEX": hand_markers[RIGHT_INDEX],
                            "PINKY": hand_markers[RIGHT_PINKY],
                            "WRIST": hand_markers[RIGHT_WRIST]
                        }
                        right_hand = process_hand(hm, hand_landmarker, frame)
                    for p in landmark_points:
                        cv.circle(*p)
                    if left_hand is not None:
                        hand_lm_3d = [{"X": v["3d_body"][0], "Y": v["3d_body"][1], "Z": v["3d_body"][2]} for k, v in left_hand.items() if "Handedness" != k]
                        hand_lm_3d = pd.DataFrame(hand_lm_3d)#, columns=["X", "Y", "Z"])
                        fig.add_scatter3d(x=hand_lm_3d['X'], y=hand_lm_3d['Y'], z=hand_lm_3d['Z'])
                        hand_lm_2d = {k: v["2d_body"] for k, v in left_hand.items() if "Handedness" != k}
                        for v in hand_lm_2d.values():
                            depth = int(((v[2]-max_depth)/depth_range) * 5) + 1
                            cv.circle(frame, (int(v[0]), int(v[1])), depth, (255, 0, 0), -1)
                    if right_hand is not None:
                        hand_lm_3d = [{"X": v["3d_body"][0], "Y": v["3d_body"][1], "Z": v["3d_body"][2]} for k, v in right_hand.items() if "Handedness" != k]
                        hand_lm_3d = pd.DataFrame(hand_lm_3d)
                        # print(hand_lm_3d)
                        fig.add_scatter3d(x=hand_lm_3d['X'], y=hand_lm_3d['Y'], z=hand_lm_3d['Z'])
                        hand_lm_2d = {k: v["2d_body"] for k, v in right_hand.items() if "Handedness" != k}
                        for k, v in hand_lm_2d.items():
                            depth = int(((v[2]-max_depth)/depth_range) * 5) + 1
                            print(f"{k} at [{v[0]} {v[1]}]")
                            cv.circle(frame, (int(v[0]), int(v[1])), depth, (0, 255, 0), -1)
                    # gray = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
                    fig.show()
                    cv.imshow(f'frame:  {frame_idx}', frame)
                    cv.waitKey(0)
                # if  == ord('q'):
                    # break
                frame_idx = frame_idx+1
                frame_timestamp_ms = int(frame_idx*frame_length)

        cap.release()
        cv.destroyAllWindows()
    