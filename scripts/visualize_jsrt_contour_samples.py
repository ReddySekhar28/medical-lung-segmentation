
from pathlib import Path
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = (
    ROOT / "results/jsrt_diagnostics/full_contour_audit/"
    "jsrt_tile_filename_mapping.csv"
)

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/full_contour_audit/"
    "full_resolution_samples"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Deterministic representative selection.
selected = []

for category in ["Clear", "Possible", "Uncertain"]:
    subset = df[
        df["gemini_visual_classification"] == category
    ]

    if len(subset) == 0:
        continue

    count = min(4, len(subset))

    indices = np.linspace(
        0, len(subset) - 1, count, dtype=int
    )

    selected.extend(
        subset.iloc[indices].to_dict("records")
    )

fig, axes = plt.subplots(
    len(selected), 3,
    figsize=(15, 5 * len(selected))
)

for row_index, item in enumerate(selected):

    image_path = Path(item["image_path"])

    image = cv2.imread(
        str(image_path), cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(image_path)

    gx = cv2.Sobel(
        image.astype(np.float32),
        cv2.CV_32F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        image.astype(np.float32),
        cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = np.sqrt(gx**2 + gy**2)
    threshold = np.percentile(gradient, 99)
    edges = gradient >= threshold

    axes[row_index, 0].imshow(image, cmap="gray")
    axes[row_index, 0].set_title(
        f'{image_path.name}\n'
        f'{item["gemini_visual_classification"]} - Original'
    )

    axes[row_index, 1].imshow(image, cmap="gray")

    overlay = np.zeros((*image.shape, 4))
    overlay[edges] = [1, 0.3, 0, 0.9]

    axes[row_index, 1].imshow(overlay)
    axes[row_index, 1].set_title(
        f"Top 1% Sobel candidates\nThreshold: {threshold:.1f}"
    )

    axes[row_index, 2].imshow(
        gradient, cmap="inferno"
    )
    axes[row_index, 2].set_title(
        "Full-resolution gradient magnitude"
    )

    for col in range(3):
        axes[row_index, col].axis("off")

plt.tight_layout()

output_path = (
    OUTPUT_DIR / "jsrt_full_resolution_contour_samples.png"
)

plt.savefig(output_path, dpi=180, bbox_inches="tight")
plt.close()

print("Selected cases:", len(selected))

for item in selected:
    print(
        item["gemini_visual_classification"],
        item["image_filename"]
    )

print("Saved:", output_path)
