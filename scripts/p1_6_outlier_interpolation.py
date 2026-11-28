
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser

from scripts.p1_2_post_processing import (
    create_height_corrected_target,
    export_unity_csv
)

from scripts.p1_4_smoothing import (
    moving_average_smoothing
)


RAW_DIR = os.path.join(
    ROOT, "data", "raw_keypoints"
)

OUT_DIR = os.path.join(
    ROOT, "data", "processed"
)

FPS = 30
WINDOW_SIZE = 5

BONES = [
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]


# 1. Load original motion with frame numbers
def load_motion():

    path = os.path.join(
        RAW_DIR, "pretty girl.npz"
    )

    data = np.load(
        path, allow_pickle=True
    )["data"]

    df = pd.DataFrame(
        data,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    frames = []
    poses = []

    for frame, group in df.groupby("frame"):

        group = group.sort_values("landmark")

        ids = group["landmark"].to_numpy()

        if not np.array_equal(ids, np.arange(33)):
            continue

        frames.append(int(frame))

        poses.append(
            group[["x", "y", "z"]].to_numpy()
        )

    return np.array(frames), np.array(poses)


# 2. Detect abnormal poses
def detect_outliers(seq, frames):

    T = len(seq)

    invalid = ~np.isfinite(seq).all(axis=(1, 2))

    if np.all(invalid):
        raise ValueError("No valid motion frames.")

    # A. Abnormal body orientation
    shoulders = (
        seq[:, 11] + seq[:, 12]
    ) / 2

    hips = (
        seq[:, 23] + seq[:, 24]
    ) / 2

    torso_height = (
        shoulders[:, 1] - hips[:, 1]
    )

    median_height = np.nanmedian(
        torso_height[~invalid]
    )

    orientation_error = (
        torso_height <
        -max(0.03, abs(median_height) * 0.15)
    )

    # B. Abnormal bone lengths
    bone_lengths = np.stack(
        [
            np.linalg.norm(
                seq[:, a] - seq[:, b],
                axis=1
            )
            for a, b in BONES
        ],
        axis=1
    )

    median_lengths = np.nanmedian(
        bone_lengths[~invalid],
        axis=0
    )

    ratios = bone_lengths / np.maximum(
        median_lengths, 1e-8
    )

    abnormal_bones = (
        (ratios < 0.45) |
        (ratios > 1.75)
    )

    bone_error = (
        abnormal_bones.sum(axis=1) >= 3
    )

    # C. Sudden temporal discontinuity
    residuals = np.full(T, np.nan)

    body = seq[:, 11:33, :]

    for t in range(1, T - 1):

        if invalid[t-1:t+2].any():
            continue

        if frames[t+1] - frames[t-1] != 2:
            continue

        previous = body[t - 1]
        current = body[t]
        following = body[t + 1]

        expected = (previous + following) / 2

        residuals[t] = np.mean(
            np.linalg.norm(
                current - expected,
                axis=1
            )
        )

    valid_residuals = residuals[
        np.isfinite(residuals)
    ]

    temporal_error = np.zeros(
        T, dtype=bool
    )

    threshold = np.inf

    if len(valid_residuals) > 0:

        median = np.median(valid_residuals)

        mad = np.median(
            np.abs(valid_residuals - median)
        )

        threshold = max(
            0.08,
            median + 6 * 1.4826 * mad
        )

        for t in range(1, T - 1):

            if not np.isfinite(residuals[t]):
                continue

            before = np.mean(
                np.linalg.norm(
                    body[t] - body[t - 1],
                    axis=1
                )
            )

            after = np.mean(
                np.linalg.norm(
                    body[t] - body[t + 1],
                    axis=1
                )
            )

            neighbor_diff = np.mean(
                np.linalg.norm(
                    body[t - 1] - body[t + 1],
                    axis=1
                )
            )

            temporal_error[t] = (
                residuals[t] > threshold
                and min(before, after) > threshold
                and neighbor_diff < min(before, after)
            )

    outlier_mask = (
        invalid |
        orientation_error |
        bone_error |
        temporal_error
    )

    print("\n===== Outlier Detection =====")

    print(
        "Invalid coordinate frames:",
        np.sum(invalid)
    )

    print(
        "Orientation candidates:",
        np.sum(orientation_error)
    )

    print(
        "Bone length candidates:",
        np.sum(bone_error)
    )

    print(
        "Temporal candidates:",
        np.sum(temporal_error)
    )

    print(
        "Temporal threshold:",
        threshold
    )

    print(
        "Total unique outlier candidates:",
        np.sum(outlier_mask)
    )

    print(
        "Candidate frame numbers:",
        frames[outlier_mask].tolist()
    )

    return outlier_mask


# 3. Fill missing and abnormal frames
def interpolate_motion(
    frames, seq, outlier_mask
):

    valid = ~outlier_mask

    if np.sum(valid) < 2:
        raise ValueError(
            "Not enough valid frames."
        )

    valid_frames = frames[valid]
    valid_poses = seq[valid]

    # Restore the original frame timeline
    # within the detected frame range.
    full_frames = np.arange(
        frames[0], frames[-1] + 1
    )

    interpolated = np.empty(
        (len(full_frames), 33, 3)
    )

    for joint in range(33):

        for axis in range(3):

            interpolated[:, joint, axis] = (
                np.interp(
                    full_frames,
                    valid_frames,
                    valid_poses[:, joint, axis]
                )
            )

    missing_count = (
        len(full_frames) - len(frames)
    )

    longest_gap = int(max(
        0,
        np.max(np.diff(valid_frames)) - 1,
        valid_frames[0] - full_frames[0],
        full_frames[-1] - valid_frames[-1]
    ))

    print("\n===== Interpolation =====")

    print("Detected frames:", len(frames))

    print(
        "Missing internal frames:",
        missing_count
    )

    print(
        "Replaced outlier candidates:",
        np.sum(outlier_mask)
    )

    print(
        "Restored frame count:",
        len(full_frames)
    )

    print(
        "Longest reconstructed gap:",
        longest_gap
    )

    if longest_gap > 10:
        print(
            "WARNING: Inspect long gaps "
            "carefully against the source video."
        )

    return full_frames, interpolated


# 4. Final post-processing
def main():

    os.makedirs(OUT_DIR, exist_ok=True)

    frames, raw_seq = load_motion()

    if len(frames) < 3:
        raise ValueError(
            "Not enough detected frames."
        )

    outlier_mask = detect_outliers(
        raw_seq, frames
    )

    full_frames, interpolated = (
        interpolate_motion(
            frames,
            raw_seq,
            outlier_mask
        )
    )

    # Apply smoothing
    smoothed = moving_average_smoothing(
        interpolated,
        WINDOW_SIZE
    )

    # Apply height correction
    final_seq = (
        create_height_corrected_target(
            smoothed
        )
    )

    # Save final result
    npy_path = os.path.join(
        OUT_DIR,
        "pretty girl_final.npy"
    )

    csv_path = os.path.join(
        OUT_DIR,
        "pretty girl_final.csv"
    )

    np.save(npy_path, final_seq)

    np.save(
        os.path.join(
            OUT_DIR,
            "pretty girl_final_frames.npy"
        ),
        full_frames
    )

    export_unity_csv(
        final_seq,
        csv_path
    )

    print("\n===== Final Result =====")

    print("Original shape:", raw_seq.shape)
    print("Final shape:", final_seq.shape)
    print("Smoothing window:", WINDOW_SIZE)
    print("Saved:", npy_path)

    # Compare matching original frame IDs
    baseline = np.load(
        os.path.join(
            OUT_DIR,
            "pretty girl_target.npy"
        )
    )

    matched_final = final_seq[
        frames - full_frames[0]
    ]

    if baseline.shape != matched_final.shape:
        raise ValueError(
            "Comparison shape mismatch."
        )

    print("\nLeft: Height Correction")
    print("Right: Final Refined Motion")

    vis = PoseViser(fps=FPS)

    vis.play_two_sequences(
        baseline,
        matched_final,
        offset=1.5
    )


if __name__ == "__main__":
    main()
