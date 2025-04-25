import sys
# from os.path import realpath, dirname
# script_root = dirname(dirname(realpath(__file__)))
# sys.path.insert(1, "C:/Users/James/Documents/Dev/pointing_interaction_study/tracking/ubicomp/ubipoint/mmpose_dep/rtmpose3d")
sys.path.insert(1, "/home/whiff/dev/PhD/pointing_interaction/tracking/ubicomp/ubipoint/mmpose_dep/rtmpose3d")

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
    0 :  ("nose", (100, 100, 255), "head"),
    1 :  ("left eye", (100, 100, 255), "head"),
    2 :  ("right eye", (100, 100, 255), "head"),
    3 :  ("left ear", (100, 100, 255), "head"),
    4 :  ("right ear", (100, 100, 255), "head"),
    5 :  ("left shoulder", (255, 100, 100), "l_arm"),
    6 :  ("right shoulder", (100, 255, 100), "r_arm"),
    7 :  ("left elbow", (255, 100, 100), "l_arm"),
    8 :  ("right elbow", (100, 255, 100), "r_arm"),
    9 :  ("left wrist", (255, 100, 100), "l_arm"),
    10 : ("right wrist", (100, 255, 100), "r_arm"),
    11 : ("left hip", (100, 100, 100), "l_leg"),
    12 : ("right hip", (100, 100, 100), "r_leg"),
    13 : ("left knee", (100, 100, 100), "l_leg"),
    14 : ("right knee", (100, 100, 100), "r_leg"),
    15 : ("left ankle", (100, 100, 100), "l_leg"),
    16 : ("right ankle", (100, 100, 100), "r_leg")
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
    # cap = cv.VideoCapture('E:/PhD/pilot_data/2023-11-14_Precise_Single_Focused/Task 1_Miqus_12_30793.avi')
    cap = cv.VideoCapture('/mnt/c/Users/james/Downloads/Task 1_Miqus_12_30793.avi')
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
        "mmpose_dep/rtmpose3d/configs/rtmdet_m_640-8xb32_coco-person.py", 'https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth', device='cuda')
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)

    pose_estimator = init_model(
        "mmpose_dep/rtmpose3d/configs/rtmw3d-l_8xb64_cocktail14-384x288.py",
        'mmpose_dep/rtmpose3d/configs/rtmw3d-l_8xb64_cocktail14-384x288-794dbc78_20240626.pth',
        device='cuda')
    
    det_kpt_color = pose_estimator.dataset_meta.get('keypoint_colors', None)
    det_dataset_skeleton = pose_estimator.dataset_meta.get(
        'skeleton_links', None)
    det_dataset_link_color = pose_estimator.dataset_meta.get(
        'skeleton_link_colors', None)
    pose_det_dataset_name = pose_estimator.dataset_meta['dataset_name']
    
    pose_estimator.cfg.model.test_cfg.mode = 'vis'
    pose_estimator.cfg.visualizer.radius = 3
    pose_estimator.cfg.visualizer.line_width = 1
    pose_estimator.cfg.visualizer.det_kpt_color = det_kpt_color
    pose_estimator.cfg.visualizer.det_dataset_skeleton = det_dataset_skeleton
    pose_estimator.cfg.visualizer.det_dataset_link_color = det_dataset_link_color  # noqa: E501
    pose_estimator.cfg.visualizer.skeleton = det_dataset_skeleton
    pose_estimator.cfg.visualizer.link_color = det_dataset_link_color
    pose_estimator.cfg.visualizer.kpt_color = det_kpt_color
    visualizer = VISUALIZERS.build(pose_estimator.cfg.visualizer)

    frame_timestamp_ms = 0
    frame_idx = 0
    frame_rate = cap.get(cv.CAP_PROP_FPS)
    print(frame_rate, cap.isOpened())
    frame_length = 1000 / frame_rate
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    frame_idx = int(0.1*frame_count)
    frame_timestamp_ms = int(frame_idx * frame_length)
    seek_success = cap.set(cv.CAP_PROP_POS_FRAMES, 6100)
    print(f"Seek to frame: {frame_idx} was successful: {seek_success}")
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
            # cv.imwrite("C:/Users/James/Documents/Dev/pointing_interaction_study/tracking/ubicomp/ubipoint/mmpose_dep/rtmpose3d/demo/test_img.png", frame)
            # exit()
            # print("Scheduling Task")
            print(f"Frame Dim: {frame.shape}")

            det_result = inference_detector(detector, frame)
            pred_instance = det_result.pred_instances.cpu().numpy()
            # pose = get_pose(frame, inferencer, frame_idx>6000)
            bboxes = pred_instance.bboxes
            bboxes = bboxes[pred_instance.scores > 0.8]
            pose_est_results = inference_topdown(pose_estimator, frame, bboxes)

            if True: # frame_idx % 100 == 0: #frame_idx>6000:
                # vis = Pose3dLocalVisualizer(backend='opencv')
                for idx, pose_est_result in enumerate(pose_est_results):
                    print(pose_est_results[idx])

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

                    keypoints = -keypoints[..., [0, 2, 1]] # eh?

                    print(keypoints)
                    pose_est_results[idx].pred_instances.keypoints = keypoints

                    # # rebase height (z-axis)
                    # if not args.disable_rebase_keypoint:
                    #     keypoints[..., 2] -= np.min(
                    #         keypoints[..., 2], axis=-1, keepdims=True)
                    # pose_est_results[idx].pred_instances.keypoints = keypoints
                    world_markers = np.zeros((len(landmarks), 3))
                    segments = []
                    scores = []
                    max_depth = np.min(keypoints[0][:, 2])
                    min_depth = np.max(keypoints[0][:, 2])
                    depth_range = min_depth - max_depth
                    
                    pose_est_results = sorted(
                        pose_est_results, key=lambda x: x.get('track_id', 1e4)
                    )
                    x_3d, y_3d, z_3d = np.split(keypoints[(keypoint_scores>0.3), :3], [1, 2], axis=1)
                    world_markers = {
                        "x": x_3d.reshape(-1),
                        "y": y_3d.reshape(-1),
                        "z": z_3d.reshape(-1)
                    }
                    print(world_markers)
                    for i, lm_idx in enumerate(landmarks.keys()):
                        lm = keypoints[0][lm_idx]
                        depth = int(((lm[2]-max_depth)/depth_range) * 5) + 1  # Clip z to between -1.0 and 1.0
                        # print(depth)
                        colour = landmarks[lm_idx][1] #(int(255 * (1 - depth)), 0, int(255 * depth))  # Red for close, blue for far
                        # world_markers[i] = lm
                        # Map depth value to color
                        # Convert landmark positions to pixel coordinates
                        # h, w, _ = frame.shape
                        
                        score = pose_est_results[idx].pred_instances.keypoint_scores[0][lm_idx]
                        scores.append(score)
                        if score > 0.3:
                            segments.append(landmarks[lm_idx][2])
                            x_pos = int(pose_est_results[idx].pred_instances.transformed_keypoints[0][lm_idx][0])
                            y_pos = int(pose_est_results[idx].pred_instances.transformed_keypoints[0][lm_idx][1])
                            # y_pos = int(lm[1] * h)
                            cv.circle(frame, (x_pos, y_pos), depth, colour, -1)

                    pred_3d_data_samples = merge_data_samples(pose_est_results)
                    pred_3d_instances = pred_3d_data_samples.get('pred_instances', None)

                    # scores = np.array(scores)
                    # world_markers = world_markers[(scores>0.3)]
                    # world_markers = pd.DataFrame(world_markers)
                    # world_markers["segment"] = segments
                    for k, v in world_markers.items():
                        print(f"{k}: {len(v)}")

                    
                    x_c = np.mean(keypoints[(keypoint_scores>0.3), 0]) #if valid.any() else 0
                    y_c = np.mean(keypoints[(keypoint_scores>0.3), 1]) #if valid.any() else 0
                    z_c = np.mean(keypoints[(keypoint_scores>0.3), 2]) #if valid.any() else 0

                    fig = px.scatter_3d(world_markers, x='x', y='y', z='z', )#, color="segment")
                    axis_limit = 1.7
                    fig.update_xaxes(range=[x_c - axis_limit / 2, x_c + axis_limit / 2])
                    fig.update_xaxes(range=[y_c - axis_limit / 2, y_c + axis_limit / 2])
                    fig.update_xaxes(range=[min(0, z_c - axis_limit / 2), z_c + axis_limit / 2])
                    fig.show()

                    # visualizer.add_datasample(
                    #     'result',
                    #     frame,
                    #     data_sample=pred_3d_data_samples,
                    #     det_data_sample=pred_3d_data_samples,
                    #     draw_gt=False,
                    #     draw_2d=True,
                    #     dataset_2d=pose_det_dataset_name,
                    #     dataset_3d=pose_det_dataset_name,
                    #     show=True,
                    #     draw_bbox=True,
                    #     kpt_thr=0.3,
                    #     convert_keypoint=False,
                    #     axis_limit=400,
                    #     axis_azimuth=70,
                    #     axis_elev=15,
                    #     num_instances=len(pose_est_results),
                    #     wait_time=0
                    # )
                    
                    cv.imshow(f'frame:  {frame_idx}', frame)
                    cv.waitKey(0)
                    print(pose_est_results[idx])
                # vis.add_datasample('result', image=frame, data_sample=pose_est_results, det_data_sample=pose_est_results, draw_2d=True, show=True)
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
