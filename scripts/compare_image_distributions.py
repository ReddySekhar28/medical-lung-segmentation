
import cv2
import numpy as np
import pandas as pd

train = pd.read_csv("data/splits/train_split.csv")
jsrt = pd.read_csv("data/splits/jsrt_external_pfs.csv")

print(f"{'DATASET':10} {'PATIENT':12} {'MEAN':>8} {'MEDIAN':>8} {'DARK%':>8} {'BRIGHT%':>9}")

for label, dataframe in [
    ("TRAIN", train.head(5)),
    ("JSRT", jsrt.head(5))
]:
    for _, row in dataframe.iterrows():
        image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)

        if image is None:
            print("Could not read:", row["image_path"])
            continue

        image = cv2.resize(image, (256, 256))

        mean = image.mean()
        median = np.median(image)
        dark = (image < 30).mean() * 100
        bright = (image > 225).mean() * 100

        print(
            f"{label:10} {row['patient_id']:12} "
            f"{mean:8.2f} {median:8.1f} "
            f"{dark:8.2f} {bright:9.2f}"
        )
