
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

for name, csv_path in DATASETS.items():
    df = pd.read_csv(csv_path)

    means = []
    stds = []
    p05 = []
    p25 = []
    p50 = []
    p75 = []
    p95 = []

    for _, row in df.iterrows():
        path = ROOT / str(row["image_path"])
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(path)

        img = cv2.resize(img, (256, 256),
                         interpolation=cv2.INTER_AREA)

        img = img.astype(np.float32) / 255.0

        mu = img.mean()
        sigma = img.std()

        normalized = (img - mu) / (sigma + 1e-8)

        means.append(normalized.mean())
        stds.append(normalized.std())

        percentiles = np.percentile(
            normalized, [5, 25, 50, 75, 95]
        )

        p05.append(percentiles[0])
        p25.append(percentiles[1])
        p50.append(percentiles[2])
        p75.append(percentiles[3])
        p95.append(percentiles[4])

    print(f"\n{name} ({len(df)} images)")
    print(f"Mean normalized mean: {np.mean(means):.6f}")
    print(f"Mean normalized std:  {np.mean(stds):.6f}")
    print(f"Mean P05: {np.mean(p05):.4f}")
    print(f"Mean P25: {np.mean(p25):.4f}")
    print(f"Mean P50: {np.mean(p50):.4f}")
    print(f"Mean P75: {np.mean(p75):.4f}")
    print(f"Mean P95: {np.mean(p95):.4f}")
