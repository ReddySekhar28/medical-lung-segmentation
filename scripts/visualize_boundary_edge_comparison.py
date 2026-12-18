
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import LungDataset, JSRTDataset

OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/boundary_edge_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "Internal Test": (
        LungDataset(
            ROOT / "data/splits/test_internal_split.csv",
            is_train=False
        ),
        OUTPUT_DIR / "internal_test_edge_statistics.csv"
    ),
    "JSRT": (
        JSRTDataset(
            ROOT / "data/splits/jsrt_external_pfs.csv"
        ),
        OUTPUT_DIR / "jsrt_edge_statistics.csv"
    )
}


def calculate_boundary(mask):
    mask = mask.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)

    eroded = cv2.erode(mask, kernel, iterations=1)
    dilated = cv2.dilate(mask, kernel, iterations=1)

    return dilated.astype(bool) & ~eroded.astype(bool)


def calculate_edges(image):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

    return np.sqrt(gx ** 2 + gy ** 2)


fig, axes = plt.subplots(2, 3, figsize=(15, 10))

selected_cases = []
all_edge_maps = []

# First pass: select median cases and calculate edge maps.
for row_index, (name, (dataset, csv_path)) in enumerate(DATASETS.items()):

    statistics = pd.read_csv(csv_path)

    median_value = statistics["boundary_edge_mean"].median()

    selected_row = statistics.iloc[
        (statistics["boundary_edge_mean"] - median_value)
        .abs()
        .argsort()
        .iloc[0]
    ]

    patient_id = str(selected_row["patient_id"])

    matching_indices = [
        i for i in range(len(dataset))
        if str(dataset.df.iloc[i]["patient_id"]) == patient_id
    ]

    if not matching_indices:
        raise ValueError(f"Patient not found: {patient_id}")

    sample = dataset[matching_indices[0]]

    image = sample["image"].squeeze(0).numpy().astype(np.float32)
    mask = sample["mask"].squeeze(0).numpy() > 0.5

    boundary = calculate_boundary(mask)
    edge_map = calculate_edges(image)

    selected_cases.append({
        "name": name,
        "patient_id": patient_id,
        "boundary_edge_mean": selected_row["boundary_edge_mean"],
        "image": image,
        "mask": mask,
        "boundary": boundary,
        "edge_map": edge_map
    })

    all_edge_maps.append(edge_map)

# Use one shared edge-map intensity scale for fair visual comparison.
edge_vmax = np.percentile(
    np.concatenate([x.ravel() for x in all_edge_maps]),
    99
)

for row_index, case in enumerate(selected_cases):

    image = case["image"]
    mask = case["mask"]
    boundary = case["boundary"]
    edge_map = case["edge_map"]

    # Original normalized X-ray
    axes[row_index, 0].imshow(
        image,
        cmap="gray",
        vmin=-2.5,
        vmax=1.5
    )
    axes[row_index, 0].set_title(
        f"{case['name']}\n{case['patient_id']} - Original"
    )

    # Ground-truth mask boundary overlay
    axes[row_index, 1].imshow(
        image,
        cmap="gray",
        vmin=-2.5,
        vmax=1.5
    )

    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[boundary] = [1, 0, 0, 1]

    axes[row_index, 1].imshow(overlay)
    axes[row_index, 1].set_title("Ground-truth boundary")

    # Sobel gradient magnitude
    axes[row_index, 2].imshow(
        edge_map,
        cmap="gray",
        vmin=0,
        vmax=edge_vmax
    )
    axes[row_index, 2].set_title(
        f"Sobel edge map\nMean boundary edge: "
        f"{case['boundary_edge_mean']:.3f}"
    )

    for column in range(3):
        axes[row_index, column].axis("off")

fig.suptitle(
    "Internal Test vs JSRT: Boundary and Edge Comparison",
    fontsize=16
)

plt.tight_layout()

output_file = OUTPUT_DIR / "median_boundary_edge_comparison_v1.png"

fig.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nSelected representative cases:")

for case in selected_cases:
    print(
        f"{case['name']}: {case['patient_id']} | "
        f"Boundary edge mean: {case['boundary_edge_mean']:.5f}"
    )

print("\nVisualization saved:")
print(output_file)
