import sys
# from os.path import realpath, dirname
# script_root = dirname(dirname(realpath(__file__)))
sys.path.insert(1, "C:/Users/James/Documents/Dev/pointing_interaction_study/tracking/ubicomp/ubipoint/mmpose_dep/rtmpose3d")

from mmpose.utils import adapt_mmdet_pipeline
from mmpose.apis import MMPoseInferencer, init_model, inference_topdown
from mmpose.visualization import Pose3dLocalVisualizer
from mmpose.registry import VISUALIZERS
from mmpose.structures import (PoseDataSample, merge_data_samples,
                               split_instances)
from mmdet.apis import inference_detector, init_detector
import torch
import numpy as np
import pandas as pd
import cv2 as cv
import plotly.express as px
from rich.console import Console
from rich.progress import Progress
# import mmpose.rtmpose3d

from multiprocessing import Pool, TimeoutError, JoinableQueue
import asyncio

print(torch.cuda.is_available())


# model_path = './pose_landmarker_full.task'

# Create a pose landmarker instance with the video mode:

# cap = cv.VideoCapture('E:/PhD/pilot_data/2023-11-14_Precise_Single_Focused/Task 1_Miqus_13_30797.avi')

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

def get_pose(frame, inferencer, show):
    print("Starting")
    out = next(inferencer(frame, show, ))
    print(f"processed")
    return out

def get_next_frame(cap):
    if cap.isOpened():
        # print("Reading Frame")
        return cap.read()
    else:
        print("No Frame to Read")
        return None

# video_frame_queue = JoinableQueue(1000)
# processed_queue = 
def main():
    cap = cv.VideoCapture('E:/PhD/pilot_data/2023-11-14_Precise_Single_Focused/Task 1_Miqus_13_30797.avi')
    # inferencer = MMPoseInferencer(
    #     pose3d='mmpose_dep/rtmw3d-l_8xb64_cocktail14-384x288.py',
    #     pose3d_weights='mmpose_dep/rtmw3d-l_cock14-0d4ad840_20240422.pth',
    #     det_model='mmpose_dep/rtmdet_m_640-8xb32_coco-person.py',
    #     det_weights='https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth'
    # )
    # inferencer = MMPoseInferencer(
    #     det_model='mmpose_dep/rtmdet_m_640-8xb32_coco-person.py',
    #     det_weights='https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth',
    #     pose3d='mmpose_dep/rtmpose3d/configs/rtmw3d-l_8xb64_cocktail14-384x288.py',
    #     pose3d_weights='mmpose_dep/rtmpose3d/configs/rtmw3d-l_8xb64_cocktail14-384x288-794dbc78_20240626.pth',
    #     device='cuda'
    # )

    detector = init_detector(
        "mmpose_dep/rtmdet_m_640-8xb32_coco-person.py", 'https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth', device='cuda')
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)

    pose_estimator = init_model(
        "mmpose_dep/rtmpose3d/configs/rtmw3d-l_8xb64_cocktail14-384x288.py",
        'mmpose_dep/rtmpose3d/configs/rtmw3d-l_8xb64_cocktail14-384x288-794dbc78_20240626.pth',
        device='cuda')
    frame_timestamp_ms = 0
    frame_idx = 0
    frame_rate = cap.get(cv.CAP_PROP_FPS)
    frame_length = 1000 / frame_rate
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    frame_idx = int(0.1*frame_count)
    frame_timestamp_ms = int(frame_idx * frame_length)
    seek_success = cap.set(cv.CAP_PROP_POS_FRAMES, 6100)
    print(f"Seek to frame: {frame_idx} was successful: {seek_success}")
    ret, frame = cap.read()
    vis = VISUALIZERS.build(pose_estimator.cfg.visualizer)
    with Progress() as p_bar:
        c_task = p_bar.add_task(f"Extracting Pose Data", total=frame_count-frame_idx)
        while cap.isOpened():
            # if frame is read correctly ret is True
            ret = get_next_frame(cap)
            if ret is None:
                print("Unable to retrieve frame as capture closed...")
                break
            ret, frame = ret
            if not ret:
                print("Can't receive frame (stream end?). Exiting ...")
                break
            # print("Scheduling Task")

            det_result = inference_detector(detector, frame)
            pred_instance = det_result.pred_instances.cpu().numpy()
            # pose = get_pose(frame, inferencer, frame_idx>6000)
            bboxes = pred_instance.bboxes
            bboxes = bboxes[pred_instance.scores > 0.8]
            pose_est_results = inference_topdown(pose_estimator, frame, bboxes)
            if True: #frame_idx>6000:
                # vis = Pose3dLocalVisualizer(backend='opencv')
                for idx, pose_est_result in enumerate(pose_est_results):
                    pose_est_result.track_id = pose_est_results[idx].get('track_id', 1e4)
                    pred_instances = pose_est_result.pred_instances
                    keypoints = pred_instances.keypoints
                    keypoint_scores = pred_instances.keypoint_scores
                    if keypoint_scores.ndim == 3:
                        keypoint_scores = np.squeeze(keypoint_scores, axis=1)
                        pose_est_results[
                            idx].pred_instances.keypoint_scores = keypoint_scores
                    if keypoints.ndim == 4:
                        keypoints = np.squeeze(keypoints, axis=1)

                    keypoints = -keypoints[..., [0, 2, 1]]

                    # # rebase height (z-axis)
                    # if not args.disable_rebase_keypoint:
                    #     keypoints[..., 2] -= np.min(
                    #         keypoints[..., 2], axis=-1, keepdims=True)

                    pose_est_results[idx].pred_instances.keypoints = keypoints
                    print(pose_est_results[idx])
                vis.add_datasample('result', image=frame, data_sample=pose_est_results, det_data_sample=pose_est_results, draw_2d=True, show=True)
                # pred_3d_data_samples = merge_data_samples(pose_est_results)
                # vis.show(backend='opencv')
            frame_idx = frame_idx+1
            frame_timestamp_ms = int(frame_idx*frame_length)
            p_bar.advance(c_task, advance = 1)

# print()
# Will want to get the trial frames already extracted (should be in jsons) to only process relevant frames?


main()


# # Can we refactor to read and process asynchronously (write to some buffer)
# print(f"Frame Rate: {frame_rate}, Frame Count: {frame_count}, Capture Length: {frame_count/frame_rate}s")
# # with Progress() as p_bar:
# #     c_task = p_bar.add_task(f"Extracting Pose Data", total=frame_count-frame_idx)
# while cap.isOpened():
#     ret, frame = cap.read()
#     # if frame is read correctly ret is True
#     if not ret:
#         print("Can't receive frame (stream end?). Exiting ...")
#         break
#     # p_bar.advance(c_task, advance = 1)
#     if frame_idx>6000:
#         # video_frame_queue.put_nowait(frame)
#         out = next(inferencer(frame))
#         print(f"Frame: {frame_idx} - ", end="")
#         print(out)
#         break
#     else:
#         out = next(inferencer(frame))
#     # frame_idx = frame_idx+1
#     # frame_timestamp_ms = int(frame_idx*frame_length)
