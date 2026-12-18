
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import LungDataset, JSRTDataset

OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/contour_candidates"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "Internal Test": (
        LungDataset(
            ROOT / "data/splits/test_internal_split.csv",
            is_train=False
        ),
        [0, 26, 53, 80, 106]
    ),
    "JSRT": (
        JSRTDataset(
            ROOT / "data/splits/jsrt_external_pfs.csv"
        ),
        [0, 49, 98, 147, 196, 246]
    )
}

fig, axes = plt.subplots(11, 3, figsize=(15, 35))

row_number = 0
summary = []

for dataset_name, (dataset, indices) in DATASETS.items():

    for idx in indices:

        sample = dataset[idx]
        patient_id = str(sample["patient_id"])

        image_path = Path(dataset.df.iloc[idx]["image_path"])

        # Read the original source image.
        raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if raw is None:
            raise FileNotFoundError(image_path)

        # Match the model's 256x256 input resolution.
        if raw.shape != (256, 256):
            raw = cv2.resize(
                raw,
                (256, 256),
                interpolation=cv2.INTER_AREA
            )

        # Calculate Sobel gradient magnitude.
        image_float = raw.astype(np.float32)

        gx = cv2.Sobel(image_float, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(image_float, cv2.CV_32F, 0, 1, ksize=3)

        gradient = np.sqrt(gx ** 2 + gy ** 2)

        # Identify the strongest 1% of gradient pixels.
        threshold = np.percentile(gradient, 99)

        candidate_edges = gradient >= threshold

        # Ground-truth boundary for visual comparison.
        mask = sample["mask"].squeeze(0).numpy() > 0.5

        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(
            mask.astype(np.uint8), kernel, iterations=1
        ).astype(bool)

        dilated = cv2.dilate(
            mask.astype(np.uint8), kernel, iterations=1
        ).astype(bool)

        boundary = dilated & ~eroded

        # Original image.
        axes[row_number, 0].imshow(raw, cmap="gray")
        axes[row_number, 0].set_title(
            f"{dataset_name}: {patient_id}\nOriginal image"
        )

        # Strong-gradient candidate overlay.
        axes[row_number, 1].imshow(raw, cmap="gray")

        edge_overlay = np.zeros((256, 256, 4))
        edge_overlay[candidate_edges] = [1, 0.3, 0, 0.9]

        axes[row_number, 1].imshow(edge_overlay)
        axes[row_number, 1].set_title(
            f"Top 1% gradient candidates\nThreshold: {threshold:.2f}"
        )

        # Ground-truth boundary overlay.
        axes[row_number, 2].imshow(raw, cmap="gray")

        boundary_overlay = np.zeros((256, 256, 4))
        boundary_overlay[boundary] = [0, 1, 1, 1]

        axes[row_number, 2].imshow(boundary_overlay)
        axes[row_number, 2].set_title("Ground-truth boundary")

        for col in range(3):
            axes[row_number, col].axis("off")

        summary.append({
            "dataset": dataset_name,
            "patient_id": patient_id,
            "gradient_threshold_p99": threshold,
            "candidate_pixel_percentage": (
                candidate_edges.mean() * 100
            ),
            "boundary_pixel_percentage": boundary.mean() * 100
        })

        print(
            f"{dataset_name} | {patient_id} | "
            f"Gradient threshold: {threshold:.2f}"
        )

        row_number += 1

plt.tight_layout()

figure_path = OUTPUT_DIR / "contour_candidate_inspection_v1.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")
plt.close(fig)

import pandas as pd

summary_path = OUTPUT_DIR / "contour_candidate_statistics_v1.csv"
pd.DataFrame(summary).to_csv(summary_path, index=False)

print("\nSaved visualization:", figure_path)
print("Saved statistics:", summary_path)
print("\nContour candidate inspection completed.")
