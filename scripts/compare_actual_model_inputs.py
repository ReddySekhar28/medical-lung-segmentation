
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import LungDataset, JSRTDataset

OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/actual_input_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")


DATASETS = {
    "Internal_Test": LungDataset(
        ROOT / "data/splits/test_internal_split.csv",
        is_train=False
    ),
    "JSRT": JSRTDataset(
        ROOT / "data/splits/jsrt_external_pfs.csv"
    )
}

PERCENTILES = [1, 5, 25, 50, 75, 95, 99]


def inspect_dataset(name, dataset):
    records = []

    for idx in range(len(dataset)):
        sample = dataset[idx]

        image = sample["image"].to(DEVICE).squeeze(0).numpy()
        mask = sample["mask"].squeeze(0).numpy() > 0.5

        lung_pixels = image[mask]
        background_pixels = image[~mask]

        if len(lung_pixels) == 0 or len(background_pixels) == 0:
            raise ValueError(
                f"Empty region in {name}: {sample['patient_id']}"
            )

        percentiles = np.percentile(image, PERCENTILES)

        record = {
            "patient_id": sample["patient_id"],
            "source": sample["source"],
            "min": image.min(),
            "max": image.max(),
            "mean": image.mean(),
            "std": image.std(),
            "lung_mean": lung_pixels.mean(),
            "lung_std": lung_pixels.std(),
            "background_mean": background_pixels.mean(),
            "background_std": background_pixels.std(),
            "lung_background_contrast": (
                background_pixels.mean() - lung_pixels.mean()
            )
        }

        for p, value in zip(PERCENTILES, percentiles):
            record[f"p{p:02d}"] = value

        records.append(record)

    df = pd.DataFrame(records)

    output_file = OUTPUT_DIR / f"{name.lower()}_input_statistics.csv"
    df.to_csv(output_file, index=False)

    print(f"\n{'=' * 60}")
    print(f"{name}: {len(df)} images")
    print(f"{'=' * 60}")

    columns = [
        "min", "max", "mean", "std",
        "p01", "p05", "p25", "p50",
        "p75", "p95", "p99",
        "lung_mean", "lung_std",
        "background_mean", "background_std",
        "lung_background_contrast"
    ]

    print(df[columns].mean().round(5).to_string())

    print(f"\nSaved: {output_file}")

    return df


results = {}

for name, dataset in DATASETS.items():
    results[name] = inspect_dataset(name, dataset)

print("\nActual model input audit completed.")
print("Output directory:", OUTPUT_DIR)
