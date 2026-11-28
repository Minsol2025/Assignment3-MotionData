
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser
from scripts.p1_2_post_processing import create_height_corrected_target


WINDOW_SIZE = 5

OUT_DIR = os.path.join(ROOT, "data", "processed")


def moving_average_smoothing(seq, window_size=3):

    smoothed_seq = seq.copy()

    half = window_size // 2

    for t in range(len(seq)):

        start = max(0, t - half)
        end = min(len(seq), t + half + 1)

        smoothed_seq[t] = np.mean(
            seq[start:end],
            axis=0
        )

    return smoothed_seq


def main():

    raw_path = os.path.join(
        OUT_DIR,
        "pretty girl_raw.npy"
    )

    target_path = os.path.join(
        OUT_DIR,
        "pretty girl_target.npy"
    )

    raw_seq = np.load(raw_path)
    target_seq = np.load(target_path)

    # Apply moving average smoothing
    smoothed_seq = moving_average_smoothing(
        raw_seq,
        WINDOW_SIZE
    )

    # Apply the original height correction
    smoothed_seq = create_height_corrected_target(
        smoothed_seq
    )

    # Save the new motion data
    output_path = os.path.join(
        OUT_DIR,
        f"pretty girl_smoothed_{WINDOW_SIZE}.npy"
    )

    np.save(output_path, smoothed_seq)

    print("Smoothing window:", WINDOW_SIZE)
    print("Original shape:", raw_seq.shape)
    print("Smoothed shape:", smoothed_seq.shape)
    print("Saved:", output_path)

    # Compare the two post-processing results
    vis = PoseViser(fps=30)

    vis.play_two_sequences(
        target_seq,
        smoothed_seq,
        offset=1.5
    )


if __name__ == "__main__":
    main()
