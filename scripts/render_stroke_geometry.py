
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

image_path = ROOT / "data/raw/jsrt/images/JPCLN001.jpg"
output_dir = ROOT / "results/jsrt_diagnostics/contour_stroke_geometry_v1"

image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(image_path)

gray = image.astype(np.float32)

gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
magnitude = np.sqrt(gx**2 + gy**2)

threshold = np.percentile(magnitude, 97.5)

local_maximum = magnitude >= cv2.dilate(
    magnitude, np.ones((3, 3), np.uint8)
)

edge_candidates = (magnitude >= threshold) & local_maximum

candidate_path = output_dir / "paired_edge_candidate_mask.png"
paired_edges = cv2.imread(str(candidate_path), cv2.IMREAD_GRAYSCALE)

if paired_edges is None:
    raise FileNotFoundError(candidate_path)

paired_edges = paired_edges > 0

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

axes[0, 0].imshow(image, cmap="gray")
axes[0, 0].set_title("Original JPCLN001")

axes[0, 1].imshow(magnitude, cmap="inferno")
axes[0, 1].set_title("Sobel gradient magnitude")

axes[1, 0].imshow(image, cmap="gray")
overlay = np.zeros((*image.shape, 4))
overlay[edge_candidates] = [1, 0.7, 0, 0.8]
axes[1, 0].imshow(overlay)
axes[1, 0].set_title("Strong local gradient candidates")

axes[1, 1].imshow(image, cmap="gray")
pair_overlay = np.zeros((*image.shape, 4))
pair_overlay[paired_edges] = [0, 1, 0.2, 0.95]
axes[1, 1].imshow(pair_overlay)
axes[1, 1].set_title("Paired-edge candidates")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output_path = output_dir / "stroke_geometry_diagnostic.png"
fig.savefig(output_path, dpi=180, bbox_inches="tight")
plt.close(fig)

print("Visualization saved:", output_path)
print("Strong edge candidates:", int(edge_candidates.sum()))
print("Paired-edge pixels:", int(paired_edges.sum()))
