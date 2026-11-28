
import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def extract_3d_keypoints(
    video_path,
    dir_path=RAW_KEYPOINT_DIR,
    name="Data"
):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(
        total=total_frames,
        desc="Extracting BlazePose 3D",
        ascii=True,
        dynamic_ncols=False,
        disable=True
    )

    frame_idx = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)

    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())

    print(f"Saved 3D keypoints: {out_path}")


def main():
    video_path = os.path.join(
        RAW_VIDEO_DIR,
        "pretty girl.mp4"
    )

    name = "pretty girl"

    extract_3d_keypoints(
        video_path,
        RAW_KEYPOINT_DIR,
        name
    )


if __name__ == "__main__":
    main()
