
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import LungDataset, JSRTDataset

OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/image_provenance"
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

records = []
fig, axes = plt.subplots(11, 2, figsize=(10, 35))

plot_row = 0

for dataset_name, (dataset, selected_indices) in DATASETS.items():

    print(f"\nChecking {dataset_name}")

    for idx in selected_indices:

        sample = dataset[idx]
        patient_id = str(sample["patient_id"])

        image_path = Path(dataset.df.iloc[idx]["image_path"])

        # Read original image directly from disk.
        raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if raw is None:
            raise FileNotFoundError(image_path)

        # Apply the same resizing used by the dataset loader.
        if raw.shape != (256, 256):
            raw = cv2.resize(
                raw,
                (256, 256),
                interpolation=cv2.INTER_AREA
            )

        # Actual normalized tensor received from the loader.
        loaded = sample["image"].squeeze(0).numpy().astype(np.float32)

        # Compare the raw image and loader tensor using correlation.
        raw_float = raw.astype(np.float32).ravel()
        loaded_flat = loaded.ravel()

        correlation = np.corrcoef(raw_float, loaded_flat)[0, 1]

        # Fit the best affine transformation from raw pixels
        # to normalized loader tensor.
        slope, intercept = np.polyfit(raw_float, loaded_flat, 1)

        predicted = slope * raw_float + intercept
        residual = loaded_flat - predicted

        rmse = float(np.sqrt(np.mean(residual ** 2)))

        records.append({
            "dataset": dataset_name,
            "patient_id": patient_id,
            "image_path": str(image_path),
            "correlation": correlation,
            "affine_rmse": rmse,
            "raw_min": raw.min(),
            "raw_max": raw.max(),
            "loaded_min": loaded.min(),
            "loaded_max": loaded.max()
        })

        # Display raw source and actual loader tensor.
        display_loaded = (
            loaded - loaded.min()
        ) / (loaded.max() - loaded.min() + 1e-8)

        axes[plot_row, 0].imshow(raw, cmap="gray")
        axes[plot_row, 0].set_title(
            f"{dataset_name}: {patient_id} - Original JPEG"
        )

        axes[plot_row, 1].imshow(display_loaded, cmap="gray")
        axes[plot_row, 1].set_title(
            f"Actual loader tensor\n"
            f"Correlation: {correlation:.6f}"
        )

        axes[plot_row, 0].axis("off")
        axes[plot_row, 1].axis("off")

        print(
            f"{patient_id}: correlation={correlation:.6f}, "
            f"affine RMSE={rmse:.8f}"
        )

        plot_row += 1

# Remove any unused subplot rows.
for row in range(plot_row, len(axes)):
    fig.delaxes(axes[row, 0])
    fig.delaxes(axes[row, 1])

plt.tight_layout()

figure_path = OUTPUT_DIR / "raw_vs_loader_input_v1.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")
plt.close(fig)

df = pd.DataFrame(records)

csv_path = OUTPUT_DIR / "image_provenance_audit.csv"
df.to_csv(csv_path, index=False)

print("\n==============================")
print("IMAGE PROVENANCE AUDIT SUMMARY")
print("==============================")

print(
    df.groupby("dataset")[
        ["correlation", "affine_rmse"]
    ].mean().round(8)
)

print("\nSaved figure:", figure_path)
print("Saved CSV:", csv_path)
