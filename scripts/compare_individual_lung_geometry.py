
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

def analyze(csv_path, dataset_name):
    df = pd.read_csv(csv_path)
    records = []

    for _, row in df.iterrows():
        path = ROOT / str(row["mask_path"])
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise FileNotFoundError(path)

        binary = (mask > 127).astype(np.uint8)
        h, w = binary.shape
        mid = w // 2

        for side, region in [
            ("viewer_left", binary[:, :mid]),
            ("viewer_right", binary[:, mid:])
        ]:
            ys, xs = np.where(region > 0)

            if len(xs) == 0:
                continue

            rh, rw = region.shape

            records.append({
                "side": side,
                "area_pct": len(xs) / (rh * rw) * 100,
                "cx": xs.mean() / rw,
                "cy": ys.mean() / rh,
                "bbox_width": (xs.max() - xs.min() + 1) / rw,
                "bbox_height": (ys.max() - ys.min() + 1) / rh,
                "y_min": ys.min() / rh,
                "y_max": ys.max() / rh,
            })

    result = pd.DataFrame(records)

    print(f"\n{'=' * 60}")
    print(f"{dataset_name} ({len(df)} images)")
    print("=" * 60)

    summary = result.groupby("side").agg(
        count=("area_pct", "count"),
        area_mean=("area_pct", "mean"),
        area_median=("area_pct", "median"),
        width_mean=("bbox_width", "mean"),
        height_mean=("bbox_height", "mean"),
        cx_mean=("cx", "mean"),
        cy_mean=("cy", "mean"),
        y_min_mean=("y_min", "mean"),
        y_max_mean=("y_max", "mean"),
    )

    print(summary.round(4).to_string())

if __name__ == "__main__":
    print("INDIVIDUAL LUNG GEOMETRY COMPARISON")

    for name, path in DATASETS.items():
        analyze(path, name)
