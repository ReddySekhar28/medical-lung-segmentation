
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import LungDataset, JSRTDataset

OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/boundary_edge_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "Internal_Test": LungDataset(
        ROOT / "data/splits/test_internal_split.csv",
        is_train=False
    ),
    "JSRT": JSRTDataset(
        ROOT / "data/splits/jsrt_external_pfs.csv"
    )
}

# Boundary band width, in pixels.
BOUNDARY_WIDTH = 5


def calculate_edge_strength(image):
    """
    Calculate Sobel gradient magnitude on the normalized input image.
    """
    image = image.astype(np.float32)

    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

    return np.sqrt(gx ** 2 + gy ** 2)


def analyze_sample(sample):
    image = sample["image"].squeeze(0).numpy().astype(np.float32)
    mask = sample["mask"].squeeze(0).numpy() > 0.5

    if not mask.any() or mask.all():
        raise ValueError(f"Invalid mask: {sample['patient_id']}")

    # Ground-truth boundary: pixels adjacent to both foreground
    # and background.
    kernel = np.ones((3, 3), np.uint8)
    mask_u8 = mask.astype(np.uint8)

    eroded = cv2.erode(mask_u8, kernel, iterations=1).astype(bool)
    dilated = cv2.dilate(mask_u8, kernel, iterations=1).astype(bool)

    boundary = dilated & ~eroded

    # Wider band around the boundary.
    band_kernel = np.ones(
        (2 * BOUNDARY_WIDTH + 1, 2 * BOUNDARY_WIDTH + 1),
        np.uint8
    )

    boundary_band = cv2.dilate(
        boundary.astype(np.uint8),
        band_kernel,
        iterations=1
    ).astype(bool)

    # Exclude the boundary band from the interior/background regions.
    lung_interior = eroded & ~boundary_band
    background = ~dilated & ~boundary_band

    gradient = calculate_edge_strength(image)

    def safe_mean(values):
        return float(values.mean()) if values.size else np.nan

    return {
        "patient_id": sample["patient_id"],
        "boundary_edge_mean": safe_mean(gradient[boundary]),
        "boundary_band_edge_mean": safe_mean(gradient[boundary_band]),
        "lung_interior_edge_mean": safe_mean(gradient[lung_interior]),
        "background_edge_mean": safe_mean(gradient[background]),
        "boundary_to_interior_ratio": (
            safe_mean(gradient[boundary]) /
            (safe_mean(gradient[lung_interior]) + 1e-8)
        ),
        "boundary_to_background_ratio": (
            safe_mean(gradient[boundary]) /
            (safe_mean(gradient[background]) + 1e-8)
        )
    }


all_results = {}

for dataset_name, dataset in DATASETS.items():
    records = []

    print(f"\nAnalyzing {dataset_name}: {len(dataset)} images")

    for index in range(len(dataset)):
        sample = dataset[index]
        records.append(analyze_sample(sample))

        if (index + 1) % 50 == 0:
            print(f"Processed {index + 1}/{len(dataset)}")

    df = pd.DataFrame(records)
    all_results[dataset_name] = df

    output_file = OUTPUT_DIR / f"{dataset_name.lower()}_edge_statistics.csv"
    df.to_csv(output_file, index=False)

    print(f"\n{dataset_name} summary:")
    print(df.drop(columns=["patient_id"]).mean().round(5).to_string())
    print(f"Saved: {output_file}")

print("\nBoundary-edge analysis completed.")
print("Output directory:", OUTPUT_DIR)
