
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.p1_2_post_processing import load_raw_keypoints
from utils.viser_test import PoseViser


def main():

    npz_path = os.path.join(
        ROOT,
        "data",
        "raw_keypoints",
        "pretty girl.npz"
    )

    raw_seq = load_raw_keypoints(npz_path)

    print("Raw motion shape:", raw_seq.shape)

    vis = PoseViser(fps=30)
    vis.play_sequence(raw_seq)


if __name__ == "__main__":
    main()
