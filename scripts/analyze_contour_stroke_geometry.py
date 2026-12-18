
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

IMAGE_PATH = ROOT / "data/raw/jsrt/images/JPCLN001.jpg"

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "contour_stroke_geometry_v1"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def shifted(array, dy, dx):
    """Shift an array without wrapping around image borders."""
    result = np.zeros_like(array)

    h, w = array.shape

    src_y1 = max(0, -dy)
    src_y2 = min(h, h - dy)
    src_x1 = max(0, -dx)
    src_x2 = min(w, w - dx)

    dst_y1 = max(0, dy)
    dst_y2 = min(h, h + dy)
    dst_x1 = max(0, dx)
    dst_x2 = min(w, w + dx)

    result[dst_y1:dst_y2, dst_x1:dst_x2] = (
        array[src_y1:src_y2, src_x1:src_x2]
    )

    return result


# --------------------------------------------------
# LOAD ORIGINAL IMAGE
# --------------------------------------------------

image = cv2.imread(
    str(IMAGE_PATH),
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

image_float = image.astype(np.float32)

print("Image:", IMAGE_PATH.name)
print("Shape:", image.shape)
print("Intensity range:", image.min(), image.max())


# --------------------------------------------------
# GRADIENT MAGNITUDE AND ORIENTATION
# --------------------------------------------------

gx = cv2.Sobel(
    image_float, cv2.CV_32F, 1, 0, ksize=3
)

gy = cv2.Sobel(
    image_float, cv2.CV_32F, 0, 1, ksize=3
)

magnitude = np.sqrt(gx**2 + gy**2)

epsilon = 1e-8

unit_x = gx / (magnitude + epsilon)
unit_y = gy / (magnitude + epsilon)

angle = np.arctan2(gy, gx)

# Quantize gradient direction into eight orientations.
direction_bins = np.round(
    angle / (np.pi / 4)
).astype(int) % 8

directions = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
]


# --------------------------------------------------
# STRONG LOCAL GRADIENT MAXIMA
# --------------------------------------------------

threshold = np.percentile(magnitude, 97.5)

local_maximum = magnitude >= cv2.dilate(
    magnitude,
    np.ones((3, 3), np.uint8)
)

edge_candidates = (
    (magnitude >= threshold)
    & local_maximum
)

print("\nGradient threshold:", round(float(threshold), 3))
print("Strong local edge candidates:", int(edge_candidates.sum()))


# --------------------------------------------------
# FIND POSSIBLE PAIRED EDGES
# --------------------------------------------------

paired_edges = np.zeros_like(edge_candidates, dtype=bool)

# A paired-edge candidate has an opposing gradient nearby.
# This is a heuristic, not proof of an artificial contour.

for direction_index, (dx, dy) in enumerate(directions):

    direction_mask = (
        edge_candidates
        & (direction_bins == direction_index)
    )

    for distance in range(2, 11):

        offset_x = dx * distance
        offset_y = dy * distance

        neighbor_magnitude = shifted(
            magnitude, offset_y, offset_x
        )

        neighbor_x = shifted(
            unit_x, offset_y, offset_x
        )

        neighbor_y = shifted(
            unit_y, offset_y, offset_x
        )

        neighbor_bins = shifted(
            direction_bins, offset_y, offset_x
        )

        neighbor_candidates = shifted(
            edge_candidates.astype(np.uint8),
            offset_y,
            offset_x,
        ).astype(bool)

        # Opposing gradient directions.
        dot_product = (
            unit_x * neighbor_x
            + unit_y * neighbor_y
        )

        opposite_gradient = dot_product <= -0.70

        sufficiently_strong = (
            neighbor_magnitude >= threshold * 0.60
        )

        valid_pair = (
            direction_mask
            & neighbor_candidates
            & opposite_gradient
            & sufficiently_strong
        )

        if valid_pair.any():

            paired_edges |= valid_pair

            paired_edges |= shifted(
                valid_pair.astype(np.uint8),
                -offset_y,
                -offset_x,
            ).astype(bool)


# --------------------------------------------------
# CONNECTED COMPONENT ANALYSIS
# --------------------------------------------------

paired_uint8 = paired_edges.astype(np.uint8)

count, labels, stats, centroids = (
    cv2.connectedComponentsWithStats(
        paired_uint8,
        connectivity=8
    )
)

component_rows = []

for component_id in range(1, count):

    x, y, width, height, area = stats[component_id]

    if area < 2:
        continue

    component_rows.append({
        "component_id": component_id,
        "x": int(x),
        "y": int(y),
        "width": int(width),
        "height": int(height),
        "area_pixels": int(area),
    })

component_df = pd.DataFrame(component_rows)

component_csv = OUTPUT_DIR / "paired_edge_components.csv"
component_df.to_csv(component_csv, index=False)


# --------------------------------------------------
# SAVE CANDIDATE MASK
# --------------------------------------------------

candidate_path = OUTPUT_DIR / "paired_edge_candidate_mask.png"

cv2.imwrite(
    str(candidate_path),
    paired_uint8 * 255
)


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 12)
)

axes[0, 0].imshow(image, cmap="gray")
axes[0, 0].set_title("Original JPCLN001")

axes[0, 1].imshow(magnitude, cmap="inferno")
axes[0, 1].set_title("Sobel gradient magnitude")

axes[1, 0].imshow(image, cmap="gray")

overlay = np.zeros(
    (image.shape[0], image.shape[1], 4)
)

overlay[edge_candidates] = [1, 0.7, 0, 0.8]

axes[1, 0].imshow(overlay)
axes[1, 0].set_title("Strong local gradient candidates")

axes[1, 1].imshow(image, cmap="gray")

pair_overlay = np.zeros(
    (image.shape[0], image.shape[1], 4)
)

pair_overlay[paired_edges] = [0, 1, 0.2, 0.95]

axes[1, 1].imshow(pair_overlay)
axes[1, 1].set_title("Possible paired-edge candidates")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = OUTPUT_DIR / "stroke_geometry_diagnostic.png"

plt.savefig(
    figure_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close()

print("\n======================================")
print("STROKE GEOMETRY DIAGNOSTIC")
print("======================================")
print("Strong edge candidates:", int(edge_candidates.sum()))
print("Paired-edge candidate pixels:", int(paired_edges.sum()))
print("Connected components:", len(component_rows))
print("Candidate mask:", candidate_path)
print("Component CSV:", component_csv)
print("Visualization:", figure_path)
print("\nNo source images or masks were modified.")
