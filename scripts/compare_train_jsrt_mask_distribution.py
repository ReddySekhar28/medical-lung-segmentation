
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

    left_ratios = []
    right_ratios = []
    total_ratios = []

    for _, row in df.iterrows():
        mask_path = ROOT / str(row["mask_path"])
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise FileNotFoundError(mask_path)

        mask = (mask > 127).astype(np.uint8)

        h, w = mask.shape
        mid = w // 2

        left = int(mask[:, :mid].sum())
        right = int(mask[:, mid:].sum())
        total = left + right

        left_ratios.append(left / (h * mid))
        right_ratios.append(right / (h * (w - mid)))
        total_ratios.append(total / (h * w))

    print(f"\n{dataset_name} ({len(df)} images)")
    print(f"Mean viewer-left occupancy:  {np.mean(left_ratios):.4f}")
    print(f"Mean viewer-right occupancy: {np.mean(right_ratios):.4f}")
    print(f"Mean total lung occupancy:   {np.mean(total_ratios):.4f}")
    print(f"Mean left/right ratio:       {np.mean(left_ratios) / (np.mean(right_ratios) + 1e-8):.4f}")

if __name__ == "__main__":
    print("=" * 60)
    print("TRAINING VS JSRT GROUND-TRUTH MASK DISTRIBUTION")
    print("=" * 60)

    for name, csv_path in DATASETS.items():
        analyze(csv_path, name)
