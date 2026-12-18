
import cv2
import numpy as np
import pandas as pd

train = pd.read_csv("data/splits/train_split.csv")
jsrt = pd.read_csv("data/splits/jsrt_external_pfs.csv")

def inspect(label, dataframe):
    print(f"\n===== {label} =====")

    for _, row in dataframe.head(5).iterrows():
        image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)

        if image is None:
            print("Could not read:", row["image_path"])
            continue

        image = cv2.resize(image, (256, 256))

        # Compare the center region with the outer image region.
        center = image[64:192, 64:192]
        border = np.concatenate([
            image[:32, :].ravel(),
            image[-32:, :].ravel(),
            image[:, :32].ravel(),
            image[:, -32:].ravel()
        ])

        print(
            row["patient_id"],
            "| center mean:", round(float(center.mean()), 2),
            "| border mean:", round(float(border.mean()), 2),
            "| center brighter:", center.mean() > border.mean()
        )

inspect("TRAIN", train)
inspect("JSRT", jsrt)
