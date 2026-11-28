
import os
import numpy as np
import pandas as pd


ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUT_DIR = os.path.join(ROOT, "data", "processed")

FPS = 30


# Major bone connections
BONE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]


# 1. Mean Joint Acceleration
def mean_joint_acceleration(seq):

    acceleration = np.diff(
        seq,
        n=2,
        axis=0
    ) * (FPS ** 2)

    magnitude = np.linalg.norm(
        acceleration,
        axis=2
    )

    return np.mean(magnitude)


# 2. Bone Length Variation
def bone_length_variation(seq):

    variations = []

    for a, b in BONE_CONNECTIONS:

        lengths = np.linalg.norm(
            seq[:, a, :] - seq[:, b, :],
            axis=1
        )

        variations.append(
            np.std(lengths)
        )

    return np.mean(variations)


# 3. Mean Joint Position Difference
def mean_joint_position_difference(seq, reference):

    difference = np.linalg.norm(
        seq - reference,
        axis=2
    )

    return np.mean(difference)


# 4. Ground Penetration Ratio
def ground_penetration(seq):

    below_ground = seq[:, :, 1] < -1e-6

    return np.mean(below_ground) * 100


def main():

    files = {
        "Raw": "pretty girl_raw.npy",
        "Height Correction": "pretty girl_target.npy",
        "Smoothing 3": "pretty girl_smoothed_3.npy",
        "Smoothing 5": "pretty girl_smoothed_5.npy",
        "Smoothing 9": "pretty girl_smoothed_9.npy"
    }

    reference = np.load(
        os.path.join(
            OUT_DIR,
            "pretty girl_target.npy"
        )
    )

    results = []

    for name, filename in files.items():

        path = os.path.join(
            OUT_DIR,
            filename
        )

        if not os.path.exists(path):
            print("Missing file:", filename)
            continue

        seq = np.load(path)

        if seq.shape != reference.shape:
            print("Shape mismatch:", filename)
            continue

        if not np.all(np.isfinite(seq)):
            print("Invalid coordinates:", filename)
            continue

        acceleration = mean_joint_acceleration(seq)

        bone_variation = bone_length_variation(seq)

        position_difference = (
            mean_joint_position_difference(
                seq,
                reference
            )
        )

        penetration = ground_penetration(seq)

        results.append({
            "Method": name,
            "Acceleration (m/s^2)": acceleration,
            "Bone Variation (m)": bone_variation,
            "Position Difference (m)": position_difference,
            "Ground Penetration (%)": penetration
        })

    df = pd.DataFrame(results)

    print("\n===== Motion Evaluation Results =====\n")

    print(
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    output_path = os.path.join(
        OUT_DIR,
        "evaluation_results.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nResults saved:", output_path)


if __name__ == "__main__":
    main()
