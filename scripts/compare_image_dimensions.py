
import cv2
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

for name, csv_path in DATASETS.items():
    df = pd.read_csv(csv_path)
    dimensions = []
    means = []
    stds = []

    for _, row in df.iterrows():
        path = ROOT / str(row["image_path"])
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(path)

        h, w = image.shape
        dimensions.append((h, w))
        means.append(image.mean())
        stds.append(image.std())

    dims = pd.DataFrame(dimensions, columns=["height", "width"])

    print(f"\n{name} ({len(df)} images)")
    print("Dimensions:")
    print(dims.describe().round(2).to_string())
    print(f"Mean image intensity: {np.mean(means):.3f}")
    print(f"Mean image standard deviation: {np.mean(stds):.3f}")
