
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

regions = {
    "top": (0.0, 0.33),
    "middle": (0.33, 0.67),
    "bottom": (0.67, 1.0),
}

for name, csv_path in DATASETS.items():
    df = pd.read_csv(csv_path)

    region_values = {key: [] for key in regions}

    for _, row in df.iterrows():
        path = ROOT / str(row["image_path"])
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(path)

        img = cv2.resize(img, (256, 256),
                         interpolation=cv2.INTER_AREA)

        img = img.astype(np.float32) / 255.0
        img = (img - img.mean()) / (img.std() + 1e-8)

        for region, (start, end) in regions.items():
            y1 = int(start * 256)
            y2 = int(end * 256)

            region_values[region].append(
                img[y1:y2, :].mean()
            )

    print(f"\n{name} ({len(df)} images)")

    for region, values in region_values.items():
        print(
            f"{region.capitalize():8s} "
            f"mean={np.mean(values):.4f}, "
            f"std={np.std(values):.4f}"
        )
