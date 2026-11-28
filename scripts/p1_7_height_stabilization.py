
import os
import sys
import numpy as np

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

from scripts.p1_6_outlier_interpolation import (
    load_motion,
    detect_outliers,
    interpolate_motion
)


OUT_DIR = os.path.join(
    ROOT, "data", "processed"
)

FPS = 30

SMOOTHING_WINDOW = 5
HEIGHT_WINDOW = 15
GROUND_WINDOW = 7

# 1: Abnormal height detection
# 2: Height detection + ground stabilization
EXPERIMENT_MODE = 2


# 1. Median filter
def median_filter(values, window_size):

    result = values.copy()
    half = window_size // 2

    for t in range(len(values)):

        start = max(0, t - half)
        end = min(
            len(values),
            t + half + 1
        )

        result[t] = np.median(
            values[start:end]
        )

    return result


# 2. Detect abnormal body height
def detect_height_outliers(seq):

    hips_y = (
        seq[:, 23, 1] +
        seq[:, 24, 1]
    ) / 2

    foot_y = np.minimum(
        seq[:, 31, 1],
        seq[:, 32, 1]
    )

    hip_height = hips_y - foot_y

    body_height = (
        np.max(seq[:, :, 1], axis=1) -
        np.min(seq[:, :, 1], axis=1)
    )

    reference_hip = median_filter(
        hip_height,
        HEIGHT_WINDOW
    )

    reference_body = median_filter(
        body_height,
        HEIGHT_WINDOW
    )

    hip_drop = (
        hip_height < reference_hip * 0.70
    ) & (
        reference_hip - hip_height > 0.12
    )

    body_drop = (
        body_height < reference_body * 0.75
    ) & (
        reference_body - body_height > 0.15
    )

    candidates = hip_drop & body_drop

    mask = np.zeros(
        len(seq), dtype=bool
    )

    indices = np.where(candidates)[0]

    if len(indices) > 0:

        groups = np.split(
            indices,
            np.where(
                np.diff(indices) > 1
            )[0] + 1
        )

        for group in groups:

            if (
                len(group) <= 5
                and group[0] > 0
                and group[-1] < len(seq) - 1
            ):
                mask[group] = True

    return mask


# 3. Stabilize ground height
def stabilized_height_correction(seq):

    result = seq.copy()

    foot_y = np.minimum(
        seq[:, 31, 1],
        seq[:, 32, 1]
    )

    stable_ground = median_filter(
        foot_y,
        GROUND_WINDOW
    )

    result[:, :, 1] -= (
        stable_ground[:, None]
    )

    min_y = np.min(
        result[:, :, 1],
        axis=1
    )

    upward_shift = np.maximum(
        -min_y, 0
    )

    result[:, :, 1] += (
        upward_shift[:, None]
    )

    return result


# 4. Main experiment
def main():

    frames, raw_seq = load_motion()

    # Existing outlier detection
    original_mask = detect_outliers(
        raw_seq,
        frames
    )

    # Existing interpolation
    full_frames, interpolated = (
        interpolate_motion(
            frames,
            raw_seq,
            original_mask
        )
    )

    # Additional height detection
    height_mask = detect_height_outliers(
        interpolated
    )

    print(
        "\n===== Additional Height Detection ====="
    )

    print(
        "Additional height candidates:",
        np.sum(height_mask)
    )

    print(
        "Candidate frame numbers:",
        full_frames[height_mask].tolist()
    )

    # Repair abnormal height frames
    valid = ~height_mask

    if np.sum(valid) < 2:
        raise ValueError(
            "Not enough valid frames."
        )

    repaired = interpolated.copy()

    for joint in range(33):

        for axis in range(3):

            repaired[:, joint, axis] = (
                np.interp(
                    full_frames,
                    full_frames[valid],
                    interpolated[
                        valid, joint, axis
                    ]
                )
            )

    # Temporal smoothing
    smoothed = moving_average_smoothing(
        repaired,
        SMOOTHING_WINDOW
    )

    # Select experiment
    if EXPERIMENT_MODE == 1:

        improved_seq = (
            create_height_corrected_target(
                smoothed
            )
        )

        suffix = "height_repaired"

    elif EXPERIMENT_MODE == 2:

        improved_seq = (
            stabilized_height_correction(
                smoothed
            )
        )

        suffix = "stabilized"

    else:

        raise ValueError(
            "EXPERIMENT_MODE must be 1 or 2."
        )

    # Save full processed data
    npy_path = os.path.join(
        OUT_DIR,
        f"pretty girl_{suffix}.npy"
    )

    csv_path = os.path.join(
        OUT_DIR,
        f"pretty girl_{suffix}.csv"
    )

    np.save(
        npy_path,
        improved_seq
    )

    export_unity_csv(
        improved_seq,
        csv_path
    )

    # Load basic Height Correction data
    baseline = np.load(
        os.path.join(
            OUT_DIR,
            "pretty girl_target.npy"
        )
    )

    # Match original detected frame numbers
    matched_improved = improved_seq[
        frames - full_frames[0]
    ]

    if baseline.shape != matched_improved.shape:
        raise ValueError(
            "Comparison shape mismatch."
        )

    print("\n===== Experiment Result =====")

    print(
        "Experiment mode:",
        EXPERIMENT_MODE
    )

    print(
        "Basic motion shape:",
        baseline.shape
    )

    print(
        "Full improved motion shape:",
        improved_seq.shape
    )

    print(
        "Comparison motion shape:",
        matched_improved.shape
    )

    print(
        "Saved:",
        npy_path
    )

    print(
        "\nLeft: Basic Height Correction"
    )

    print(
        "Right: Enhanced Post Processing"
    )

    # Compare both motion sequences
    vis = PoseViser(fps=FPS)

    vis.play_two_sequences(
        baseline,
        matched_improved,
        offset=1.5
    )


if __name__ == "__main__":
    main()
