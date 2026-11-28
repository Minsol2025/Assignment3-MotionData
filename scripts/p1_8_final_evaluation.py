
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.p1_6_outlier_interpolation import load_motion
from scripts.p1_5_evaluate_motion import (
    bone_length_variation,
    ground_penetration
)

OUT_DIR = os.path.join(
    ROOT, "data", "processed"
)

FPS = 30


# 1. Mean joint acceleration
def acceleration(seq, frames):

    acc = np.diff(seq, n=2, axis=0)
    acc *= FPS ** 2

    # Only evaluate consecutive source frames
    valid = (
        (np.diff(frames)[:-1] == 1) &
        (np.diff(frames)[1:] == 1)
    )

    if not np.any(valid):
        return np.nan

    return np.mean(
        np.linalg.norm(acc[valid], axis=2)
    )


# 2. Mean joint position difference
def position_difference(seq, reference):

    return np.mean(
        np.linalg.norm(
            seq - reference,
            axis=2
        )
    )


# 3. Foot floating ratio
def foot_floating(seq):

    foot_y = np.minimum(
        seq[:, 31, 1],
        seq[:, 32, 1]
    )

    # Lowest foot is more than 3 cm
    # above the ground
    return np.mean(foot_y > 0.03) * 100


# 4. Near-static frame ratio
def near_static_frames(seq, frames):

    displacement = np.linalg.norm(
        np.diff(seq[:, 11:33, :], axis=0),
        axis=2
    )

    mean_displacement = np.mean(
        displacement,
        axis=1
    )

    valid = np.diff(frames) == 1

    if not np.any(valid):
        return np.nan

    # Mean joint movement below 1 mm
    return np.mean(
        mean_displacement[valid] < 0.001
    ) * 100


def main():

    frames, _ = load_motion()

    baseline = np.load(
        os.path.join(
            OUT_DIR,
            "pretty girl_target.npy"
        )
    )

    full_frames = np.load(
        os.path.join(
            OUT_DIR,
            "pretty girl_final_frames.npy"
        )
    )

    if len(baseline) != len(frames):
        raise ValueError(
            "Baseline frame mismatch."
        )

    indices = np.searchsorted(
        full_frames,
        frames
    )

    if (
        np.any(indices >= len(full_frames))
        or not np.array_equal(
            full_frames[indices], frames
        )
    ):
        raise ValueError(
            "Frame alignment failed."
        )

    files = {
        "Basic Height Correction":
            "pretty girl_target.npy",

        "Smoothing 5":
            "pretty girl_smoothed_5.npy",

        "Candidate A":
            "pretty girl_final.npy",

        "Candidate B":
            "pretty girl_height_repaired.npy",

        "Candidate C":
            "pretty girl_stabilized.npy"
    }

    results = []

    for name, filename in files.items():

        path = os.path.join(
            OUT_DIR, filename
        )

        if not os.path.exists(path):
            print("Missing file:", filename)
            continue

        seq = np.load(path)

        if (
            seq.ndim != 3
            or seq.shape[1:] != (33, 3)
            or not np.all(np.isfinite(seq))
        ):
            print("Invalid motion:", filename)
            continue

        frame_count = len(seq)

        # Match the same original frame IDs
        if name.startswith("Candidate"):

            if len(seq) != len(full_frames):
                print("Frame mismatch:", filename)
                continue

            matched = seq[indices]

        else:

            matched = seq

        if matched.shape != baseline.shape:
            print("Shape mismatch:", filename)
            continue

        results.append({

            "Method": name,

            "Frames": frame_count,

            "Acceleration (m/s^2)":
                acceleration(matched, frames),

            "Bone Variation (m)":
                bone_length_variation(matched),

            "Position Difference (m)":
                position_difference(
                    matched, baseline
                ),

            "Ground Penetration (%)":
                ground_penetration(matched),

            "Foot Floating (%)":
                foot_floating(matched),

            "Near-static Frames (%)":
                near_static_frames(
                    matched, frames
                )
        })

    df = pd.DataFrame(results)

    print(
        "\n===== Final Motion Evaluation =====\n"
    )

    print(
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    output_path = os.path.join(
        OUT_DIR,
        "final_evaluation_results.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nResults saved:", output_path)


if __name__ == "__main__":
    main()
