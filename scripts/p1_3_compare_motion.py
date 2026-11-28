
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser


def main():

    raw_path = os.path.join(
        ROOT,
        "data",
        "processed",
        "pretty girl_raw.npy"
    )

    target_path = os.path.join(
        ROOT,
        "data",
        "processed",
        "pretty girl_target.npy"
    )

    raw_seq = np.load(raw_path)
    target_seq = np.load(target_path)

    print("Raw motion shape:", raw_seq.shape)
    print("Height corrected motion shape:", target_seq.shape)

    vis = PoseViser(fps=30)

    vis.play_two_sequences(
        raw_seq,
        target_seq,
        offset=1.5
    )


if __name__ == "__main__":
    main()
