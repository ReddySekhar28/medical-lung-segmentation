
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "Validation": ROOT / "data/splits/val_split.csv",
    "Internal Test": ROOT / "data/splits/test_internal_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

def analyze_dataset(csv_path, name):
    df = pd.read_csv(csv_path)
    records = []

    for _, row in df.iterrows():
        path = ROOT / str(row["mask_path"])
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise FileNotFoundError(path)

        binary = (mask > 127).astype(np.uint8)
        h, w = binary.shape

        ys, xs = np.where(binary > 0)

        if len(xs) == 0:
            continue

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        records.append({
            "cx": xs.mean() / w,
            "cy": ys.mean() / h,
            "bbox_width": (x_max - x_min + 1) / w,
            "bbox_height": (y_max - y_min + 1) / h,
            "x_min": x_min / w,
            "x_max": x_max / w,
            "y_min": y_min / h,
            "y_max": y_max / h,
        })

    result = pd.DataFrame(records)

    print(f"\n{name} ({len(result)} images)")
    print(result.mean().round(4).to_string())

if __name__ == "__main__":
    print("=" * 60)
    print("GROUND-TRUTH LUNG MASK GEOMETRY COMPARISON")
    print("=" * 60)

    for name, csv_path in DATASETS.items():
        analyze_dataset(csv_path, name)
