
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

GRID = 8
IMAGE_SIZE = 256

for name, csv_path in DATASETS.items():
    df = pd.read_csv(csv_path)

    accumulated = np.zeros((GRID, GRID), dtype=np.float64)

    for _, row in df.iterrows():
        path = ROOT / str(row["image_path"])
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(path)

        img = cv2.resize(
            img, (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        img = img.astype(np.float32) / 255.0
        img = (img - img.mean()) / (img.std() + 1e-8)

        for r in range(GRID):
            for c in range(GRID):
                y1 = r * IMAGE_SIZE // GRID
                y2 = (r + 1) * IMAGE_SIZE // GRID
                x1 = c * IMAGE_SIZE // GRID
                x2 = (c + 1) * IMAGE_SIZE // GRID

                accumulated[r, c] += img[y1:y2, x1:x2].mean()

    result = accumulated / len(df)

    print(f"\n{name} ({len(df)} images)")
    print(np.array2string(
        result,
        precision=3,
        suppress_small=True
    ))

if True:
    print("\nComparison complete.")
