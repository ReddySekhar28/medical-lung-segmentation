import cv2
import pandas as pd
import numpy as np

df = pd.read_csv("data/splits/train_split.csv")

print("===== TRAINING MASK BILATERAL ANALYSIS =====")

for source in ["Montgomery", "Shenzhen"]:
    subset = df[df["source"].str.lower() == source.lower()]

    left_counts = []
    right_counts = []
    one_sided = 0

    for _, row in subset.iterrows():
        mask = cv2.imread(row["mask_path"], 0)

        if mask is None:
            continue

        mask = cv2.resize(
            mask,
            (256, 256),
            interpolation=cv2.INTER_NEAREST
        )

        left = mask[:, :128] > 127
        right = mask[:, 128:] > 127

        left_pixels = int(left.sum())
        right_pixels = int(right.sum())

        left_counts.append(left_pixels)
        right_counts.append(right_pixels)

        if left_pixels == 0 or right_pixels == 0:
            one_sided += 1

    print(f"\nSource: {source}")
    print("Images:", len(left_counts))
    print("Mean viewer-left pixels:", round(np.mean(left_counts), 2))
    print("Mean viewer-right pixels:", round(np.mean(right_counts), 2))
    print("Masks missing one side:", one_sided)
